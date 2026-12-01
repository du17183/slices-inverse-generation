import csv
import json
from pathlib import Path

import numpy as np

from structure_metrics import ROOT, load, sha, write_json

sources=load(ROOT/"audit/source_manifest.json")
for r in sources["sources"]:
    assert sha(r["path"]) == r["sha256"]
    if r.get("copied_to"):
        assert sha(ROOT/r["copied_to"]) == r["sha256"]
for arm,r in load(ROOT/"audit/model_lock.json").items():
    if isinstance(r,dict):
        assert sha(r["path"]) == r["sha256"]
a=load(ROOT/"audit/analysis_summary.json")
assert len(a["single"])==28 and all(r["status"]=="PASS" for r in a["single"])
assert len(a["relax"])==24 and all(r["status"].startswith("CONVERGED") for r in a["relax"])
assert all(row["MaxF_eV_A"]<=.02 and (row["mode"]=="fixed" or row["stress_max_GPa"]<=.5)
           for row in a["relax"])
assert not sources["inputs"]["Ag2S2"]["dft_final_exists"]
assert not any(r["formula"]=="Ag2S2" and r["reference"] in ("pbe_final","PBE") for name in ("force","stress","geometry")
               for r in a[name])
assert all(load(ROOT/"audit/smoke"/m/"gate.json")["pass_gate"] for m in ("1m","5m"))
assert (ROOT/"audit/gpu_release_snapshot.csv").read_text().count("\n")==1
for test in ("nequip_cpu","nequip_repair","smoke_gpu","formal_gpu"):
    assert load(ROOT/"audit"/f"{test}_status.json")["status"]=="PASS"
deltas=[]
for r in a["single"]:
    q=load(ROOT/r["source"])
    if q["warm"]:
        first=q["cold_calc"]
        for x in q["warm"]:
            assert x["state_sha256"]==first["state_sha256"]
        deltas.append({
            "backend":r["backend"],"formula":r["formula"],"n_results":len(q["warm"])+1,
            "max_energy_delta_eV":max(abs(v["energy_eV"]-first["energy_eV"]) for v in q["warm"]),
            "max_force_component_delta_eV_A":max(np.max(np.abs(np.asarray(v["forces_eV_A"])-first["forces_eV_A"])).item() for v in q["warm"]),
            "max_stress_component_GPa":max(np.max(np.abs(np.asarray(v["stress_GPa"])-first["stress_GPa"])).item() for v in q["warm"]),
        })
with (ROOT/"bandgap/alignn_geometry_consistent.csv").open() as f:
    gaps=list(csv.DictReader(f))
assert len(gaps)==31 and all(r["status"]=="PASS" for r in gaps)
assert all(float(r["delta_from_same_run_input_eV"])==0.0 for r in gaps if r["prediction_policy"]=="verified_identical_state")
write_json(ROOT/"audit/delivery_verification.json",dict(sources_verified=len(sources["sources"]),single_points=28,relaxations=24,
              alignn_records=31,ag_without_final_DFT=True,source_checks=True,visible_gpu_released=True,repeat_differences=deltas))
