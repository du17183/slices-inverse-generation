"""Run native SLI2Cry through Stage 2 and preserve the exact unrelaxed endpoint."""
import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
import time
import tempfile
import traceback
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from pymatgen.core import Composition, Structure
import slices.core as core
from periodic_graph_validator import parse_text, graph_state

ROOT = Path(os.environ["ROOT"])
DATA = Path(os.environ["UPSTREAM"]) / "MatterGPT"
DECODER = None
CALLS = None
ORIGINAL_FIT = core.fmin_l_bfgs_b


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def labels(row):
    return tuple(round(float(row[k]), 10) for k in ("formation_energy_per_atom", "band_gap"))


def choose():
    by_label = defaultdict(list)
    for row in rows(DATA / "raw_mp20_dataset_mini.csv"):
        by_label[labels(row)].append(row)
    available = {}
    for split in ("train", "val"):
        available[split] = {}
        for number, row in enumerate(rows(DATA / f"0_dataset/{split}_data.csv"), start=2):
            matches = by_label[labels(row)]
            if len(matches) != 1:
                continue
            source = matches[0]
            graph = parse_text(row["SLICES"].strip())
            if Composition(Counter(graph.symbols)).reduced_composition != Composition(source["pretty_formula"]).reduced_composition:
                continue
            n = len(graph.symbols)
            degree = [0] * n
            for u, v, _ in graph.edges:
                degree[u] += 1
                degree[v] += 1
            info = graph_state(graph.symbols, graph.edges, compute_index=False)
            available[split][source["material_id"]] = {
                "id": source["material_id"], "split": split, "dataset_line": number,
                "SLICES": row["SLICES"].strip(), "ref_cif": source["cif"],
                "formula": source["pretty_formula"], "n": n, "n_elements": len(set(graph.symbols)),
                "system": row["crystal_system"], "n_edges": len(graph.edges), "max_degree": max(degree),
                "components": info["components"], "periodic_rank": info["periodic_rank"],
            }
    overlap = set(available["train"]) & set(available["val"])
    all_rows = []
    for split, count in (("train", 100), ("val", 400)):
        by_stratum = defaultdict(deque)
        eligible = [row for mid,row in available[split].items() if mid not in overlap]
        for row in sorted(eligible, key=lambda x: hashlib.sha256(("AMFR-P0-v1:"+x["id"]).encode()).digest()):
            k = (min(row["n"] // 5, 4), min(row["n_elements"], 5), row["system"],
                 min(row["n_edges"] // row["n"] // 3, 3), min(row["max_degree"] // 4, 4),
                 row["components"], row["periodic_rank"])
            row["stratum"] = k
            by_stratum[k].append(row)
        result = []
        while len(result) < count:
            assert any(by_stratum.values()), (split, len(result))
            for k in sorted(by_stratum):
                if by_stratum[k] and len(result) < count:
                    result.append(by_stratum[k].popleft())
        all_rows.extend(result)
    assert len({r["id"] for r in all_rows}) == len(all_rows)
    return all_rows


class StageBoundary(Exception):
    pass


def timed(func, key):
    def call(*args, **kwargs):
        start = time.perf_counter()
        try:
            result = func(*args, **kwargs)
            if key == "lbfgs":
                CALLS.update({f"lbfgs_{k}": v for k, v in result[2].items() if k in ("funcalls", "nit", "warnflag", "task")})
                CALLS["objective_final"] = float(result[1])
            if key == "coordinates" and "stage1_seconds" not in CALLS:
                CALLS["stage1_seconds"] = time.perf_counter() - CALLS["native_start"]
            return result
        finally:
            CALLS[key + "_seconds"] = CALLS.get(key + "_seconds", 0) + (time.perf_counter() - start)
    return call


def init():
    global DECODER
    here = tempfile.mkdtemp(prefix="amfr_worker_", dir=ROOT / "runtime/tmp")
    os.chdir(here)
    DECODER = core.SLICES(graph_method="econnn", relax_model="none")
    core.fmin_l_bfgs_b = timed(ORIGINAL_FIT, "lbfgs")
    DECODER.get_inner_p_target = timed(DECODER.get_inner_p_target, "gfn_targets")
    DECODER.get_coordinates = timed(DECODER.get_coordinates, "coordinates")

    def capture(st):
        CALLS["stage12_seconds"] = time.perf_counter() - CALLS["native_start"]
        CALLS["handoff"] = st
        raise StageBoundary("planned stage 3 handoff")

    DECODER.relax = DECODER.relax_large_cell1 = DECODER.relax_large_cell2 = capture


def run(row):
    global CALLS
    started = time.perf_counter()
    result = {"id": row["id"], "split": row["split"], "n": row["n"], "status": "FAILED"}
    capture = io.StringIO()
    CALLS = {}
    try:
        with contextlib.redirect_stdout(capture), contextlib.redirect_stderr(capture):
            ref = Structure.from_str(row["ref_cif"], fmt="cif", primitive=False)
            if ref.composition.reduced_composition != Composition(row["formula"]).reduced_composition:
                raise ValueError("CIF identity composition mismatch")
            DECODER.unstable_graph = False
            DECODER.from_SLICES(row["SLICES"], strategy=4, fix_duplicate_edge=True)
            CALLS["native_start"] = time.perf_counter()
            stages, fallback = DECODER.to_structures()
            hand = CALLS.pop("handoff", None)
            if hand is None or len(stages) != 2 or stages[-1] is not hand or fallback != 0:
                raise ValueError("the official Stage 3 boundary was not reached")
            if not 0 < len(hand) <= 20:
                raise ValueError(f"cohort has unexpected site count {len(hand)}")
            result.update(status="HANDOFF", stage1=stages[0].as_dict(), stage2=hand.as_dict(),
                          ref=ref.as_dict(), stage1_cell_condition=float(np.linalg.cond(stages[0].lattice.matrix)),
                          stage2_cell_condition=float(np.linalg.cond(hand.lattice.matrix)),
                          stage2_min_distance=float(np.min(hand.distance_matrix+np.eye(len(hand))*1e9)) if len(hand)>1 else float(min(hand.lattice.abc)))
    except Exception:
        result["exception"] = traceback.format_exc()
    result["native_output_tail"] = capture.getvalue()[-4000:]
    CALLS.pop("native_start", None)
    CALLS.pop("handoff", None)
    result["timings"] = CALLS
    result["wall_seconds"] = time.perf_counter() - started
    return result


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["manifest", "smoke", "full"])
    cli.add_argument("--workers", type=int, default=6)
    args = cli.parse_args()
    directory = ROOT / "amfr/profiling"
    manifest = directory / "cohort.jsonl"
    if args.mode == "manifest":
        with manifest.open("x") as file:
            for row in choose():
                file.write(json.dumps(row) + "\n")
        return
    cohorts = [json.loads(line) for line in manifest.open()]
    if args.mode == "smoke":
        cohorts = cohorts[:12]
    with (directory / f"{args.mode}_stage12.jsonl").open("x") as file, ProcessPoolExecutor(
        max_workers=args.workers, initializer=init
    ) as pool:
        for i, result in enumerate(pool.map(run, cohorts), 1):
            file.write(json.dumps(result, allow_nan=False) + "\n")
            file.flush()
            if i % 10 == 0 or args.mode == "smoke":
                print(i, result["id"], result["status"], round(result["wall_seconds"], 3), flush=True)


if __name__ == "__main__":
    main()
