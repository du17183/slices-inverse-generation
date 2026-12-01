"""Apply the frozen CPU backend and replay independently selected endpoints."""
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure

from freeze import ROOT, P14, read_lines

sys.path.insert(0, str(P14 / "scripts"))
import evaluate as base

PLAN = json.loads((ROOT / "configs/design.json").read_text())


def dump(path, obj):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".partial")
    with temp.open("x") as f:
        json.dump(obj, f, allow_nan=False)
        f.write("\n")
    temp.rename(path)


def calculate(task):
    output, row = task
    base.OUT = Path(output)
    # Keep postprocessing RNG independent of arm order and worker scheduling.
    recon_rng = row["rng_seed"] + row["candidate_id"]
    np.random.seed(recon_rng)
    random.seed(recon_rng)
    if row["dead_step"] is not None:
        return dict(row, status="CONSTRAINT_DEAD_END", syntax_valid=False, parse_ok=False,
                    native_graph_ok=False, full_reconstruction=False, reasonable=False,
                    relax_converged=None, wall_s=0.)
    return base.calculate(row)


def arm_directory(folder):
    folder.mkdir(parents=True)
    for name in ("structures", "worker_logs"):
        (folder/name).mkdir()
    return str(folder)


def campaign():
    pending = {x["id"]: x for x in PLAN["blocks"]}
    start = time.monotonic()
    scratch = ROOT / "runtime/reconstruction"
    scratch.mkdir()
    with ProcessPoolExecutor(max_workers=24, initializer=base.init, initargs=(str(scratch),)) as pool:
        while pending:
            operations = {}
            for key, block in tuple(pending.items()):
                folder = ROOT / "runs" / key
                if not (folder / "timing.json").is_file():
                    continue
                for arm in PLAN["arms"]:
                    raw = read_lines(folder / f"{arm}.jsonl")
                    assert len(raw) == block["count"]
                    output = arm_directory(folder / arm / "evaluation")
                    for row in raw:
                        row["decode_this"] = True
                    operations[output] = [pool.submit(calculate, (output, row)) for row in raw]
                del pending[key]
            for output, futures in operations.items():
                rows = [f.result() for f in futures]
                dump(Path(output) / "outcomes.json", rows)
                print(output.removeprefix(str(ROOT)+"/"), sum(r["reasonable"] for r in rows),
                      len(rows), flush=True)
            if pending and not operations:
                status = ROOT / "logs/gpu_campaign_exit.txt"
                if status.is_file() and status.read_text().strip() != "0 0":
                    raise RuntimeError(f"GPU campaign stopped. Retained {len(pending)} incomplete blocks.")
                time.sleep(2)
    dump(ROOT / "logs/reconstruction_wall.json", {"wall_s": time.monotonic()-start, "workers": 24})


def independent():
    selections = []
    original_outcomes = {}
    for block in PLAN["blocks"]:
        for arm in ("C0", "C2"):
            source = ROOT / "runs" / block["id"] / arm / "evaluation"
            for row in json.loads((source / "outcomes.json").read_text()):
                key = block["run"], arm
                original_outcomes.setdefault(key, []).append((source, row))
    for (run, arm), candidates in original_outcomes.items():
        choice = next((x for x in candidates if x[1]["reasonable"]), None)
        if choice is None:
            choice = next((x for x in candidates if x[1]["native_graph_ok"]), None)
        if choice is None:
            selections.append({"run":run,"arm":arm,"missing":True})
            continue
        source, row = choice
        target = ROOT / "runs" / "independent_reconstruction" / run / arm
        arm_directory(target)
        clean = {k:v for k,v in row.items() if k not in (
            "syntax_valid", "parse_ok", "native_graph_ok", "full_reconstruction", "reasonable",
            "minimum_periodic_distance_A", "volume_per_atom_A3", "lattice_condition", "composition",
            "elements", "collision", "energy_per_atom_eV", "structure_json", "eform_proxy", "error",
            "traceback", "status", "stages", "relax_converged", "wall_s")}
        selections.append(dict(run=run, arm=arm, source=str(source), target=str(target),
                               original=row, input=clean))
    scratch = ROOT / "runtime/reconstruction_replay"
    scratch.mkdir()
    replayable = [r for r in selections if not r.get("missing")]
    with ProcessPoolExecutor(max_workers=12, initializer=base.init, initargs=(str(scratch),)) as pool:
        fresh = list(pool.map(calculate, [(r["target"],r["input"]) for r in replayable]))
    matcher = StructureMatcher(ltol=.2, stol=.3, angle_tol=5)
    for selection, replay in zip(replayable, fresh, strict=True):
        row = selection["original"]
        selection.update(replay=replay, match=None, geometry_same=row["reasonable"]==replay["reasonable"])
        if row["full_reconstruction"] and replay["full_reconstruction"]:
            old = Structure.from_dict(json.loads((Path(selection["source"]) / row["structure_json"]).read_text()))
            new = Structure.from_dict(json.loads((Path(selection["target"]) / replay["structure_json"]).read_text()))
            selection["match"] = bool(old.composition == new.composition and matcher.fit(old,new))
        elif row["full_reconstruction"] or replay["full_reconstruction"]:
            selection["match"] = False
        dump(Path(selection["target"]) / "replay.json", selection)
    dump(ROOT/"data/independent_reconstruction.json", selections)


if __name__ == "__main__":
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    campaign()
    independent()
