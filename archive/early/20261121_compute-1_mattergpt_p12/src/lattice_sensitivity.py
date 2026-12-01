"""Probe each admitted endpoint at the lower, tested cutoff."""
import json

from pymatgen.core import Structure

from pilot import PANELS, ROOT, run_job, write_json
from summarize import choose_stage, resolve_state, statuses
from offline_inventory import table

bench = json.loads((ROOT / "audit/parallel_benchmark.json").read_text())
cpus = [r[1] for r in json.loads((ROOT / "audit/cpu_selection.json").read_text())["selected"]][:bench["chosen"]]
jobs = statuses()
rows = []
for f in PANELS:
    state_path = resolve_state(f)
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    if not state.get("pass"):
        rows.append({"formula": f, "status": "NOT_ELIGIBLE_MAIN_GATE_FAILED"})
        continue
    comp = [x for x in state["comparison"] if x["family"] == "cutoff" and x["pass"]][-1]
    lower = jobs[comp["a"]]
    old = choose_stage(jobs, state, f, "cell_ions")
    final = choose_stage(jobs, state, f, "final")
    source = Structure.from_dict(json.loads((ROOT / old["path"] / "endpoint.json").read_text()))
    trial, path = run_job(f, "cutoff_lattice_probe", source, "vc-relax", final["grid"],
                          (lower["cutoff_wfc_Ry"], lower["cutoff_rho_Ry"]), state["chosen_spin"], cpus)
    ok = trial["pass_execution"] and trial.get("bfgs_converged") and trial.get("max_force_eV_A", float("inf")) <= .02 \
        and trial.get("max_abs_stress_GPa", float("inf")) <= .5
    row = {"formula": f, "status": "PASSED_ON_LOWER_CUTOFF" if ok else "FAILED_ON_LOWER_CUTOFF",
           "lower_cutoff_wfc_Ry": lower["cutoff_wfc_Ry"], "upper_cutoff_wfc_Ry": old["cutoff_wfc_Ry"],
           "source_job": old["id"], "trial_job": trial["id"], "grid": final["grid"],
           "reported_force_eV_A": trial.get("max_force_eV_A"), "reported_stress_GPa": trial.get("max_abs_stress_GPa")}
    if ok:
        s = Structure.from_dict(json.loads((path / "endpoint.json").read_text()))
        row.update(difference_a_b_c_A=[b-a for a,b in zip(source.lattice.abc, s.lattice.abc)],
                   difference_angles_deg=[b-a for a,b in zip(source.lattice.angles, s.lattice.angles)],
                   difference_volume_A3=s.volume-source.volume)
    rows.append(row)
table(ROOT / "convergence/Cutoff_Lattice_Sensitivity.csv", rows)
