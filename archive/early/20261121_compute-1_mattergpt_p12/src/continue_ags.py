"""One bounded continuation after the original Ag₂S₂ queue records a timeout."""
import json

import numpy as np
from pymatgen.core import Structure

import workflow
from pilot import ROOT, grid_at, sssp_cutoffs
from pilot_pools import run_job
from summarize import statuses


state_path = ROOT / "structures/AgS/workflow_status.json"
saved = json.loads(state_path.read_text())
old_jobs = statuses()
old_ids = saved["tasks"]
timed_out = [old_jobs[i] for i in old_ids if old_jobs[i].get("timed_out")]
if saved.get("pass") or len(timed_out) != 1 or len(saved.get("spin_initializations", [])) != 3:
    raise SystemExit("No eligible original AgS timeout with three completed spin initializations")
if not all(json.loads((ROOT / f"structures/{f}/workflow_status.json").read_text())["pass"]
           for f in ("Si", "NaCl", "BaS")):
    raise SystemExit("Earlier controls did not all complete")
bench = json.loads((ROOT / "audit/parallel_benchmark.json").read_text())
cpus = [r[1] for r in json.loads((ROOT / "audit/cpu_selection.json").read_text())["selected"]][:bench["chosen"]]
if len(cpus) != 8:
    raise SystemExit("The contingency requires the same eight verified cores")
structure = Structure.from_dict(json.loads((ROOT / "structures/AgS/normalized.json").read_text()))
anchor, path = run_job("AgS", "mpi_pool8_anchor", structure, "scf", grid_at(structure, .30),
                       sssp_cutoffs(structure, 1), "staggered", cpus)
ref = old_jobs["AgS_init_staggered"]
check = {"reference": ref["id"], "anchor":anchor["id"], "pass":False,
         "layout":"eight rank, one rank per k pool",
         "wall_ratio":anchor["wall_s"]/ref["wall_s"]}
if anchor["pass_execution"]:
    check.update(workflow.agreement(ref, anchor, len(structure)))
    check["pass"] = (check["abs_dE_eV_atom"] <= 1e-5 and check["max_dF_eV_A"] <= 1e-4
                     and check["max_dStress_GPa"] <= 1e-3 and check["same_class"]
                     and check["abs_dIndirect_gap_eV"] is not None
                     and check["abs_dIndirect_gap_eV"] <= 1e-4 and check["wall_ratio"] <= .75)
(ROOT / "audit/ag_mpi_pool_anchor.json").write_text(json.dumps(check, indent=2, allow_nan=False) + "\n")
if not check["pass"]:
    raise SystemExit("8-pool validation failed or did not improve wall time. See recorded anchor.")


def reuse_or_continue(formula, name, s, mode, grid, cutoffs, spin, cores, parent=None, points=None):
    previous = old_jobs.get(f"{formula}_{name}")
    if previous and previous["pass_execution"]:
        previous_path = ROOT / previous["path"]
        expected = Structure.from_dict(json.loads((previous_path / "input.json").read_text()))
        if (spin != previous["spin"] or list(grid) != previous["grid"] or list(cutoffs) !=
            [previous["cutoff_wfc_Ry"], previous["cutoff_rho_Ry"]] or expected != s or parent is not None):
            raise RuntimeError(f"Prior accepted job identity mismatch: {previous['id']}")
        print(f"REUSE {previous['id']}", flush=True)
        return previous, previous_path
    return run_job(formula, name+"_pool8", s, mode, grid, cutoffs, spin, cores, parent, points)


record_json = workflow.write_json


def preserve_original(path, data):
    if path == state_path:
        path = path.with_name("workflow_status_pool8.json")
    return record_json(path, data)


workflow.run_job = reuse_or_continue
workflow.write_json = preserve_original
workflow.process("AgS", cpus)
