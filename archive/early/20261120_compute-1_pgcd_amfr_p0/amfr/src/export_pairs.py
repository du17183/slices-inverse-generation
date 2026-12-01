"""Flatten AMFR handoffs and paired outcomes, preserving missing and failed requests."""
import csv
import json
from pathlib import Path
import numpy as np

P=Path("amfr/profiling")
OUT=Path("amfr/results")


def records(path):
    return {r["id"]:r for r in map(json.loads,(P/path).open())}


early=records("full_stage12.jsonl")
stage=records("full_det_stage3.jsonl")
cohort=records("cohort.jsonl")
assert set(early)==set(cohort)==set(stage)
rows=[]
for mid, origin in cohort.items():
    cpu=early[mid]
    gpu=stage[mid]
    row={k:origin[k] for k in ("id","split","n","n_elements","system","components","periodic_rank","n_edges","max_degree")}
    row.update(status_stage12=cpu["status"],cpu_elapsed_s=cpu["wall_seconds"],
               stage12_failure=cpu.get("exception","").strip().splitlines()[-1] if cpu.get("exception") else "")
    for key in ("stage1_seconds","stage12_seconds","gfn_targets_seconds","lbfgs_seconds","lbfgs_nit",
                "lbfgs_funcalls","lbfgs_warnflag","objective_final"):
        row[key]=cpu["timings"].get(key)
    for arm in ("B0","B1","B3"):
        record=gpu["arms"].get(arm,{})
        for k in ("status","converged","qualified","match","crystal_hit","steps","retry","routing_compute_seconds",
                  "route","min_distance","volume_per_atom","energy_eV_atom","max_force","max_abs_stress","matcher_rms_normalized"):
            row[arm+"_"+k]=record.get(k)
        if record.get("endpoint_error") or record.get("exception"):
            row[arm+"_error"]=(record.get("exception") or record.get("endpoint_error")).strip().splitlines()[-1]
        else:
            row[arm+"_error"]=""
    a,b=(gpu.get("endpoints",{}).get(k) for k in ("B0","B3"))
    row["B0_B3_exact_final_structure"] = a==b if a is not None and b is not None else None
    if a is not None and b is not None:
        row["B0_B3_max_lattice_difference_A"]=float(np.max(np.abs(np.array(a["lattice"]["matrix"])-b["lattice"]["matrix"])))
        va=np.array([r["abc"] for r in a["sites"]])
        vb=np.array([r["abc"] for r in b["sites"]])
        if va.shape==vb.shape:
            d=va-vb
            row["B0_B3_max_fractional_difference_pbc"]=float(np.max(np.abs(d-np.rint(d))))
    rows.append(row)
with (OUT/"endpoint_pairs.csv").open("x",newline="") as f:
    fields=list(dict.fromkeys(field for r in rows for field in r))
    w=csv.DictWriter(f,fields)
    w.writeheader()
    w.writerows(rows)
