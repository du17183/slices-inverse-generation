"""Run the pinned SLICES reconstruction while measuring unmodified native calls."""
import argparse
import contextlib
import functools
import json
import os
import time
import traceback
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import networkx as nx
import numpy as np
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from slices import core
from slices.core import SLICES

from diagnose_graphs import periodic_metrics, write_csv

DECODER = None
TELEMETRY = None
PHASE = "idle"
CHEMICAL_POTENTIALS = json.loads(
    (Path(__file__).resolve().parents[1] / "upstream/MatterGPT/2_decode/workflow/chemPotMP.json").read_text())


def instrument(function, name):
    @functools.wraps(function)
    def run(*args, **kwargs):
        if TELEMETRY is None:
            return function(*args, **kwargs)
        global PHASE
        previous = PHASE
        PHASE = name
        start = time.perf_counter()
        try:
            result = function(*args, **kwargs)
            if name == "geometric_fit":
                info = result[2]
                TELEMETRY["fit_steps"] = int(info["nit"])
                TELEMETRY["fit_converged"] = info["warnflag"] == 0
                TELEMETRY["fit_task"] = str(info["task"])
            if name == "optimizer_run" and isinstance(result, (bool, np.bool_)):
                TELEMETRY.setdefault("optimizer_returns", []).append(bool(result))
                TELEMETRY["relax_converged"] = bool(result)
            if name == "relaxer" and isinstance(result, dict):
                for key in ("retry", "preoptimized", "steps"):
                    if key in result:
                        TELEMETRY[f"relax_{key}"] = result[key]
            return result
        except Exception as exc:
            TELEMETRY["stage_errors"].append(
                {"stage": name, "exception": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
            raise
        finally:
            times = TELEMETRY["timings"]
            times[name] = times.get(name, 0.0) + time.perf_counter() - start
            PHASE = previous
    return run


def initialize(out, backend):
    global DECODER
    scratch = out / "workers" / str(os.getpid())
    scratch.mkdir(parents=True)
    os.chdir(scratch)
    DECODER = SLICES(graph_method="econnn", relax_model=backend)
    if DECODER.relaxer is not None:
        from ase.optimize import BFGS, FIRE
        for cls in (BFGS, FIRE):
            cls.run = instrument(cls.run, "optimizer_run")
        DECODER.relaxer.relax = instrument(DECODER.relaxer.relax, "relaxer")
    core.run_gfnff_helper = instrument(core.run_gfnff_helper, "gfnff")
    core.fmin_l_bfgs_b = instrument(core.fmin_l_bfgs_b, "geometric_fit")
    for function in ("simple_cycle_basis", "get_lattice_basis", "get_cocycle_basis", "get_metric_tensor"):
        setattr(core.Net, function, instrument(getattr(core.Net, function), "topological_embedding"))
    for function, name in (("convert_graph", "graph_construction"), ("from_SLICES", "parse"),
                           ("get_inner_p_target", "geometry_target"), ("relax", "native_refinement"),
                           ("relax_large_cell1", "native_refinement"), ("relax_large_cell2", "native_refinement")):
        setattr(SLICES, function, instrument(getattr(SLICES, function), name))


def quotient(symbols, edges):
    graph = nx.MultiGraph()
    for i, name in enumerate(symbols):
        graph.add_node(i, symbol=name)
    graph.add_edges_from((int(i), int(j)) for i, j in edges)
    return graph


def labelled_edges(edges, images):
    counts = Counter()
    for (i, j), image in zip(edges, images, strict=True):
        a, b = int(i), int(j)
        v = tuple(int(x) for x in image)
        counts[min((a, b, *v), (b, a, *(-x for x in v)))] += 1
    return counts


def topology(symbols, edges, images, structure):
    graph = DECODER.structure2structure_graph(structure).graph
    b_edges, b_images = [], []
    for a, b, dd in graph.edges(data=True):
        shift = np.array(dd.get("to_jimage", (0, 0, 0))) - np.array(dd.get("from_jimage", (0, 0, 0)))
        b_edges.append((a, b))
        b_images.append(tuple(int(x) for x in shift))
    b_symbols = [site.specie.symbol for site in structure]
    before = labelled_edges(edges, images)
    after = labelled_edges(b_edges, b_images)
    multigraph_equiv = nx.is_isomorphic(quotient(symbols, edges), quotient(b_symbols, b_edges),
                                      node_match=lambda x, y: x["symbol"] == y["symbol"])
    exact_order = symbols == b_symbols
    direct_similarity = sum((before & after).values()) / max(1, sum((before | after).values()))
    original = periodic_metrics(symbols, edges, images)
    reconstructed = periodic_metrics(b_symbols, b_edges, b_images)
    return {"composition_preserved": Counter(symbols) == Counter(b_symbols),
            "species_order_preserved": exact_order, "quotient_species_isomorphic": multigraph_equiv,
            "direct_labelled_edges_exact": before == after if exact_order else None,
            "direct_labelled_edge_jaccard": direct_similarity if exact_order else None,
            "source_cycle_rank": original["cycle_translation_rank"],
            "reconstructed_cycle_rank": reconstructed["cycle_translation_rank"],
            "reconstructed_edge_count": len(b_edges),
            "source_edges": [list(k) + [n] for k, n in sorted(before.items())],
            "reconstructed_edges": [list(k) + [n] for k, n in sorted(after.items())]}


def observations(structure):
    matrix = np.array(structure.lattice.matrix)
    positions = np.array(structure.frac_coords)
    volume = float(structure.volume)
    if not (np.isfinite(matrix).all() and np.isfinite(positions).all() and np.isfinite(volume) and volume > 0):
        raise ValueError("nonfinite positions/cell or nonpositive volume")
    distances = structure.distance_matrix.copy()
    np.fill_diagonal(distances, np.inf)
    image_shifts = np.array([(i, j, k) for i in range(-1, 2) for j in range(-1, 2)
                             for k in range(-1, 2) if i or j or k])
    nearest = min(float(distances.min()), float(np.linalg.norm(image_shifts @ matrix, axis=1).min()))
    symmetry_error = None
    try:
        system = SpacegroupAnalyzer(structure, symprec=0.01).get_crystal_system()
    except Exception as exc:
        system = None
        symmetry_error = f"{type(exc).__name__}: {exc}"
    return {"volume": volume, "volume_per_atom": volume / len(structure),
            "max_cell_length": max(structure.lattice.abc),
            "shortest_periodic_distance": nearest, "short_distance_flag": nearest < 0.5,
            "reconstructed_system": system, "symmetry_error": symmetry_error}


def reconstruct(row, out):
    global TELEMETRY
    cid = row["candidate_id"]
    if not row["decode_eligible"]:
        return {"candidate_id": cid, "decode_status": "REJECTED_NATIVE_GATE", "decode_eligible": False}
    start = time.perf_counter()
    rec = {"candidate_id": cid, "decode_eligible": True, "backend": DECODER.relax_model,
           "timings": {}, "stage_errors": [], "fit_converged": None, "relax_converged": "UNKNOWN"}
    TELEMETRY = rec
    stage = "parse"
    with (out / "worker_logs" / f"{cid}.log").open("x") as logfile:
        with contextlib.redirect_stdout(logfile), contextlib.redirect_stderr(logfile), warnings.catch_warnings():
            warnings.simplefilter("once")
            try:
                DECODER.unstable_graph = False
                DECODER.from_SLICES(row["SLICES"], strategy=4, fix_duplicate_edge=True)
                symbols = DECODER.atom_symbols.copy()
                edges, images = DECODER.edge_indices.copy(), DECODER.to_jimages.copy()
                stage = "to_structures"
                t0 = time.perf_counter()
                structures, energy = DECODER.to_structures()
                rec["timings"]["to_structures"] = time.perf_counter() - t0
                rec["stages_returned"] = len(structures)
                stage = "structure_output"
                rec["structures"] = []
                for idx, structure in enumerate(structures, 1):
                    path = out / "structures" / f"{cid}_stage{idx}.cif"
                    structure.to(filename=str(path))
                    rec["structures"].append(str(path))
                stage = "structure_checks"
                rec.update(instrument(observations, stage)(structures[-1]))
                rec["abnormal_lattice"] = rec["max_cell_length"] > 10000 or rec["volume_per_atom"] < 2.0
                if DECODER.relax_model == "none":
                    rec["decode_status"] = "EMBEDDING_ONLY"
                elif len(structures) != 3:
                    rec["decode_status"] = "REFINEMENT_FAILED"
                    rec["failure_stage"] = "native_refinement"
                elif rec["max_cell_length"] > 10000:
                    rec["decode_status"] = "FAILED_OFFICIAL_LATTICE_CHECK"
                    rec["failure_stage"] = "structure_checks"
                elif not np.isfinite(energy):
                    raise ValueError("nonfinite final potential energy per atom")
                else:
                    rec["energy_per_atom"] = energy
                    amounts = structures[-1].composition.get_el_amt_dict()
                    missing = sorted(set(amounts) - CHEMICAL_POTENTIALS.keys())
                    if missing:
                        rec["eform_reference_missing"] = missing
                    else:
                        rec["eform_ml_per_atom"] = energy - sum(
                            CHEMICAL_POTENTIALS[el] * n for el, n in amounts.items()) / sum(amounts.values())
                    rec["decode_status"] = "FULL_STRUCTURE_RETURNED"
                stage = "topology_check"
                try:
                    rec.update(instrument(topology, stage)(symbols, edges, images, structures[-1]))
                except Exception as exc:
                    rec["topology_error"] = f"{type(exc).__name__}: {exc}"
                if len(structures) == 3:
                    stage = "pre_refinement_checks"
                    try:
                        pre = instrument(observations, stage)(structures[1])
                        rec["pre_refinement_min_distance"] = pre["shortest_periodic_distance"]
                        rec["pre_refinement_volume_per_atom"] = pre["volume_per_atom"]
                        before_refine = instrument(topology, "pre_refinement_topology")(
                            symbols, edges, images, structures[1])
                        for key in ("quotient_species_isomorphic", "direct_labelled_edges_exact",
                                    "direct_labelled_edge_jaccard", "reconstructed_cycle_rank"):
                            rec[f"pre_refinement_{key}"] = before_refine[key]
                    except Exception as exc:
                        rec["pre_refinement_observation_error"] = f"{type(exc).__name__}: {exc}"
            except Exception as exc:
                phase = rec["stage_errors"][0]["stage"] if stage == "to_structures" and rec["stage_errors"] else stage
                rec.update(decode_status="FAILED", failure_stage=phase,
                           failure=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    rec["wall_seconds"] = time.perf_counter() - start
    TELEMETRY = None
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ids", type=Path)
    ap.add_argument("--reuse", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--backend", choices=["auto", "none"], default="auto")
    args = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.environ.get("SLICES_DEVICE") != "cpu":
        ap.error("require CUDA hidden and SLICES_DEVICE=cpu")
    out = args.out.resolve()
    rows = json.loads(args.graphs.read_text())
    if args.ids:
        ids = json.loads(args.ids.read_text())
        rows = [r for r in rows if r["candidate_id"] in set(ids)]
        assert len(rows) == len(ids)
    prior = {}
    if args.reuse:
        prior = {r["candidate_id"]: r for r in (json.loads(line) for line in args.reuse.read_text().splitlines())}
        if any(r.get("backend") != ("none" if args.backend == "none" else "nequip-s+l")
               for r in prior.values() if r["decode_eligible"]):
            raise ValueError("pilot backend inconsistent")
    for name in ("workers", "worker_logs", "structures"):
        (out / name).mkdir(parents=True, exist_ok=False)
    results = {}
    start = time.monotonic()
    with (out / "decode_progress.jsonl").open("x", buffering=1) as stream:
        def save(result):
            results[result["candidate_id"]] = result
            stream.write(json.dumps(result, allow_nan=False) + "\n")

        with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize, initargs=(out, args.backend)) as pool:
            futures = {}
            for row in rows:
                cid = row["candidate_id"]
                if cid in prior:
                    save(prior[cid])
                elif not row["decode_eligible"]:
                    save({"candidate_id": cid, "decode_status": "REJECTED_NATIVE_GATE", "decode_eligible": False})
                else:
                    futures[pool.submit(reconstruct, row, out)] = cid
            for number, future in enumerate(as_completed(futures), 1):
                try:
                    save(future.result())
                except Exception as exc:
                    save({"candidate_id": futures[future], "decode_status": "WORKER_ERROR", "decode_eligible": True,
                          "failure_stage": "worker", "failure": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
                if number % 10 == 0:
                    print(f"{number}/{len(futures)} new eligible, {time.monotonic() - start:.2f} s", flush=True)
    ordered = [results[row["candidate_id"]] for row in rows]
    write_csv(out / "decode_results.csv", ordered)
    summary = Counter(r["decode_status"] for r in ordered)
    (out / "run_summary.json").write_text(json.dumps({"counts": summary, "wall_seconds": time.monotonic() - start,
                                                     "workers": args.workers, "backend_requested": args.backend}))
    print(summary, flush=True)


if __name__ == "__main__":
    main()
