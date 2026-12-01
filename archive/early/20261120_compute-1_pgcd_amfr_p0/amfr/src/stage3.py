"""Execute paired native or budgeted NequIP relaxations at the saved native Stage 3 boundary."""
import argparse
import contextlib
import io
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from ase.optimize import BFGS, FIRE
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.analysis.local_env import CovalentRadius
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from slices.core import SLICES
from slices.relax_backends import NequIPRelaxer, closest_pair_ratio

ROOT = Path(os.environ["ROOT"])
OUTPUT = ROOT / "amfr/profiling"
PROTOCOL = json.loads((ROOT / "amfr/configs/protocol.json").read_text())
MATCHER = StructureMatcher(ltol=.2, stol=.3, angle_tol=5)
RUN_STATES = None


def observe_run(fn, name):
    def run(self, *args, **kwargs):
        converged = fn(self, *args, **kwargs)
        if RUN_STATES is not None:
            RUN_STATES.append({"optimizer": name, "converged": bool(converged), "steps": self.nsteps})
        return converged
    return run


def point(relaxer, structure):
    atoms = AseAtomsAdaptor.get_atoms(structure)
    atoms.calc = relaxer.relax_calc
    force = float(np.linalg.norm(atoms.get_forces(), axis=1).max())
    stress = float(np.abs(atoms.get_stress()).max())
    energy = float(atoms.get_potential_energy() / len(atoms))
    if not np.isfinite([force, stress, energy]).all():
        raise FloatingPointError("nonfinite OAM-L energy, force or stress")
    return {"max_force": force, "max_abs_stress": stress, "energy_eV_atom": energy}


def anatomy(s):
    images = s.lattice.get_points_in_sphere([[0., 0., 0.]], [0., 0., 0.], min(s.lattice.abc) + 1e-7)
    self_image = min(float(row[1]) for row in images if row[1] > 1e-8)
    unlike_site = float(np.min(s.distance_matrix + np.eye(len(s)) * 1e9))
    max_radius = max(CovalentRadius.radius.get(site.specie.symbol, 1.5) for site in s)
    distance = min(self_image, unlike_site)
    ratio = min(float(closest_pair_ratio(s)), self_image / (2 * max_radius))
    return {"min_distance": distance, "covalent_ratio": ratio,
            "volume_per_atom": float(s.volume / len(s)), "condition": float(np.linalg.cond(s.lattice.matrix))}


def run_relax(rx, structure, steps):
    global RUN_STATES
    RUN_STATES = []
    captured = io.StringIO()
    started = time.perf_counter()
    try:
        with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
            result = rx.relax(structure, fmax=.2, steps=steps)
            torch.cuda.synchronize()
    except Exception:
        return {"status": "FAILED", "exception": traceback.format_exc(), "seconds": time.perf_counter() - started,
                "optimizer_runs": RUN_STATES, "log_tail": captured.getvalue()[-2500:]}, None
    endpoint = result["final_structure"]
    optimizer = RUN_STATES.copy()
    record = {"status": "RETURNED", "optimizer_runs": optimizer, "steps": int(result["steps"]),
              "retry": int(result["retry"]), "preoptimized": bool(result["preoptimized"]),
              "seconds": time.perf_counter() - started, "log_tail": captured.getvalue()[-2500:],
              "energy_eV_atom": float(result["trajectory"].energies[-1] / len(endpoint)),
              "converged": bool(optimizer and optimizer[-1]["converged"])}
    try:
        record.update(point(rx, endpoint), **anatomy(endpoint))
        torch.cuda.synchronize()
    except Exception:
        record["endpoint_error"] = traceback.format_exc()
    record["including_endpoint_seconds"] = time.perf_counter() - started
    return record, endpoint


def qualifies(record):
    return bool(record["status"] == "RETURNED" and record["converged"] and "endpoint_error" not in record
                and record["max_force"] <= .20 and record["volume_per_atom"] >= 2 and record["min_distance"] >= .50
                and record["covalent_ratio"] >= .50 and np.isfinite(record["condition"]))


def decorate(record, s, ref, info):
    record["qualified"] = qualifies(record)
    if s is None:
        record["match"] = False
        record["crystal_hit"] = False
        return
    try:
        record["match"] = bool(MATCHER.fit(ref, s))
        rms = MATCHER.get_rms_dist(ref, s) if record["match"] else None
        record["matcher_rms_normalized"] = None if rms is None else float(rms[0])
    except Exception:
        record["match"] = False
        record["match_error"] = traceback.format_exc()
    try:
        record["crystal_hit"] = SpacegroupAnalyzer(s, symprec=.01).get_crystal_system() == info["system"]
    except Exception:
        record["crystal_hit"] = False
        record["symmetry_error"] = traceback.format_exc()


def can_try_short(props, geom, row):
    return (
        row["timings"].get("lbfgs_warnflag", 0) == 0
        and geom["covalent_ratio"] >= PROTOCOL["min_short_covalent_ratio"]
        and geom["volume_per_atom"] >= PROTOCOL["min_volume_per_atom"]
        and geom["condition"] <= PROTOCOL["max_lattice_condition"]
        and props["max_force"] <= PROTOCOL["max_short_initial_force"]
        and props["max_abs_stress"] <= PROTOCOL["max_short_initial_stress_eV_A3"]
    )


def case(rx, row, manifest, repeat=False):
    receipt = {"id": row["id"], "split": row["split"], "stage12_status": row["status"], "arms": {}}
    if row["status"] != "HANDOFF":
        return receipt
    s = Structure.from_dict(row["stage2"])
    ref = Structure.from_dict(row["ref"])
    arms = receipt["arms"]
    endpoints = {}
    # Rotate measured B0/B1/B3 order against cache/temperature drift.
    order = ["B0", "B1", "B3"]
    shift = int.from_bytes(row["id"].encode(), "little") % len(order)
    for label in order[shift:] + order[:shift] + (["B2"] if repeat else []):
        start = time.perf_counter()
        if label == "B3":
            route = "FULL"
            try:
                initial = point(rx, s)
                geom = anatomy(s)
                try_short = can_try_short(initial, geom, row)
                receipt.update(initial=initial, geometry=geom)
            except Exception:
                receipt["initial_error"] = traceback.format_exc()
                try_short = False
            spent_short = None
            if try_short:
                short, trial = run_relax(rx, s, PROTOCOL["short_steps"])
                if qualifies(short) and short["max_abs_stress"] <= PROTOCOL["max_short_force_stress_eV_A3"] and not short["retry"]:
                    record, endpoint = short, trial
                    route = "SHORT"
                else:
                    spent_short = short
                    route = "SHORT_THEN_FULL"
            if route != "SHORT":
                record, endpoint = run_relax(rx, s, 100)
            record.update(route=route, short_trial=spent_short)
        else:
            record, endpoint = run_relax(rx, s, 12 if label == "B1" else 100)
        record["routing_compute_seconds"] = time.perf_counter() - start
        evaluation_started = time.perf_counter()
        decorate(record, endpoint, ref, manifest)
        record["evaluation_seconds"] = time.perf_counter() - evaluation_started
        arms[label] = record
        if endpoint is not None:
            endpoints[label] = endpoint.as_dict()
    if repeat:
        # Full native entry point once, with the original baked-in BFGS/fmax/step policy.
        native = SLICES(graph_method="econnn", relax_model="nequip-l")
        native.unstable_graph = False
        native.from_SLICES(manifest["SLICES"], strategy=4, fix_duplicate_edge=True)
        states, e = native.to_structures()
        receipt["official_three_stage_count"] = len(states)
        early = Structure.from_dict(row["stage1"])
        if len(states) != 3 or "B0" not in endpoints or "B2" not in endpoints:
            receipt["official_split_match"] = False
        else:
            a, b = Structure.from_dict(endpoints["B0"]), Structure.from_dict(endpoints["B2"])
            same = lambda x, y: x.species == y.species and np.allclose(x.frac_coords, y.frac_coords, atol=2e-6, rtol=0) and np.allclose(x.lattice.matrix, y.lattice.matrix, atol=2e-6, rtol=0)
            receipt["official_split_match"] = (same(states[0], early) and same(states[1], s) and
                same(states[2], a) and same(a, b) and abs(float(e) - arms["B0"]["energy_eV_atom"]) <= 2e-6)
    receipt["endpoints"] = endpoints
    return receipt


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["smoke", "full"])
    cli.add_argument("--input", type=Path)
    cli.add_argument("--tag", default="")
    args = cli.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "4"
    assert torch.cuda.device_count() == 1 and "H20" in torch.cuda.get_device_name(0)
    assert os.environ["SLICES_DEVICE"] == "cuda"
    deterministic = args.tag == "_det"
    if deterministic:
        assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
        torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    print("deterministic", torch.are_deterministic_algorithms_enabled(), flush=True)
    BFGS.run = observe_run(BFGS.run, "BFGS")
    FIRE.run = observe_run(FIRE.run, "FIRE")
    root = ROOT / "runtime/tmp/amfr_gpu"
    root.mkdir(exist_ok=True)
    os.chdir(root)
    rx = NequIPRelaxer("nequip-l", "cuda", optimizer="BFGS")
    print("Model", rx.description, "load seconds", time.perf_counter() - started, flush=True)
    manifest = {r["id"]: r for r in map(json.loads, (OUTPUT/"cohort.jsonl").open())}
    source = args.input or OUTPUT / f"{args.mode}_stage12.jsonl"
    with (OUTPUT / f"{args.mode}{args.tag}_stage3.jsonl").open("x") as out:
        for i, row in enumerate(map(json.loads, source.open()), 1):
            result = case(rx, row, manifest[row["id"]], repeat=args.mode=="smoke")
            out.write(json.dumps(result, allow_nan=False)+"\n")
            out.flush()
            if i % 10 == 0 or args.mode == "smoke":
                print(i, row["id"], result.get("official_split_match"), result["arms"].get("B3",{}).get("route"), flush=True)
    print("completed", i, "elapsed", time.perf_counter() - started,
          "GPU peak bytes", torch.cuda.max_memory_allocated(), flush=True)


if __name__ == "__main__":
    main()
