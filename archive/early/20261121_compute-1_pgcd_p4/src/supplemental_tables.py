"""Fixed-bin distribution overlap, atom-count/chemistry strata, and reconstruction receipts."""
from collections import Counter
import csv
import json
import os
from pathlib import Path

import numpy as np

root=Path(os.environ["P4"])
rows=[json.loads(x) for x in (root/"periodic_rank/structures.jsonl").read_text().splitlines()]
tm=set("Sc Ti V Cr Mn Fe Co Ni Cu Zn Y Zr Nb Mo Tc Ru Rh Pd Ag Cd Hf Ta W Re Os Ir Pt Au Hg".split())


def write(path,records):
    with (root/path).open("x",newline="") as f:
        writer=csv.DictWriter(f,dict.fromkeys(k for r in records for k in r))
        writer.writeheader()
        writer.writerows(records)


strata=[]
overlap=[]
for method in ("official","econnn","crystalnn","brunnernn","mininn"):
    for fold in ("train","val","test","all"):
        cohort=[r for r in rows if fold=="all" or fold==r["split"]]
        records=[(r, r["official"]["rank_max_component"] if method=="official" else
                  r["alternatives"][method].get("rank_max_component")) for r in cohort]
        for dim in range(4):
            use=[r for r,d in records if d==dim]
            counts=Counter()
            for r in use:
                bin_code=str(min((int(r["n_atoms_CIF"])-1)//5,3)+1)
                category=("single_element" if len(r["elements"])==1 else
                          "multielement_with_TM" if tm&r["elements"].keys() else "other_multielement")
                counts[bin_code,category]+=1
            for (bin_code,cat),n in sorted(counts.items()):
                strata.append(dict(method=method,fold=fold,rank=dim,
                                  atom_count_bin={"1":"1–5","2":"6–10","3":"11–15","4":"16–20"}[bin_code],
                                  chemistry=cat,n=n))
        for label,boundaries in [("formation_energy_per_atom",[-np.inf,-4,-3,-2,-1,-.5,0,np.inf]),
                                  ("band_gap",[-np.inf,1e-9,.5,1,2,3,5,8,np.inf])]:
            low=np.array([r[label] for r,d in records if d is not None and d<3])
            high=np.array([r[label] for r,d in records if d==3])
            a=dict(method=method,fold=fold,label=label,low_n=len(low),high_n=len(high),
                   bin_edges=json.dumps([str(v) for v in boundaries]))
            if len(low) and len(high):
                h1=np.histogram(low,boundaries)[0]/len(low)
                h2=np.histogram(high,boundaries)[0]/len(high)
                a.update(histogram_overlap=float(np.minimum(h1,h2).sum()),
                         mean_low_minus_high=float(low.mean()-high.mean()))
            overlap.append(a)
write("periodic_rank/stratification.csv",strata)
write("property_analysis/histogram_overlap.csv",overlap)
results=[]
for phase in ("initial","matched_rank0_diagnostic","mixed_component"):
    for line in (root/f"reconstruction/{phase}/reconstruction.jsonl").read_text().splitlines():
        rec=json.loads(line)
        results.append(dict(panel=phase,candidate=rec["candidate_id"],rank=rec["rank"],components=rec["component_ranks"],
            native_strict=rec["official_strict"],stage1=rec["stage1_returned"],stage2=rec["stage2_returned"],
            stage3=rec["stage3_returned"],converged=rec["relax_converged"],
            status=rec["decode_status"],failure=rec.get("failure"),failure_stage=rec.get("failure_stage"),
            reference=rec["reference_index"],stage3_match=rec["match"].get("3"),
            minimum_distance_A=rec.get("shortest_periodic_distance"),
            energy_eV_per_atom=rec.get("energy_per_atom"),elapsed_s=rec["wall_seconds"],
            structure=rec.get("structures",[None])[-1],source_sha256=rec["source_sha256"]))
write("reconstruction/reconstruction_results.csv",results)
write("reconstruction/rank0_cases.csv",[r for r in results if r["rank"]==0])
