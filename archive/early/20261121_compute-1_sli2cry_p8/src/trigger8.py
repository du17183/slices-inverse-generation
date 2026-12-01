"""Compare trigger timing on held-apart calibration and validation traces only."""
import time

import numpy as np

from common8 import P8,Stage2,SPEC,context_file,csvout,jsonl,projected_gradient,seed_for,sources,write_json
from escape8 import baseline
from hvp8 import Face,BranchError,confirm,lance


def main():
    src=sources(); observed=[]
    summaries={}
    for cohort in ("cal","val"):
        u=sorted(jsonl(context_file(cohort)),key=lambda r:seed_for(cohort+r["id"]))[:12]
        for case in u:
            id=case["id"]
            c=Stage2(case["input"],src[id]["SLICES"])
            a=baseline(c,"B1",True)
            steps=[np.asarray(s["x"]) for s in a["trace"]]
            f=[s["last_f"] for s in a["trace"]]
            pgtol=c.settings["pgtol"]
            pg=[projected_gradient(x,c.model.analytic(x)[1],c.lo,c.hi) for x in steps]
            rel=[(old-new)/max(1.,abs(old),abs(new)) for old,new in zip(f,f[1:])] if f else []
            at={
               "periodic_every_10":steps[9:40:10],
               "small_PG": [steps[i] for i,x in enumerate(pg) if x<=50*pgtol][:1],
               "three_small_decreases":[steps[i+1] for i in range(2,len(rel))
                 if max(rel[i-2:i+1]) <= 50*c.settings["factr"]*np.finfo(float).eps][:1],
               "analytic_terminal":[a["x"]]}
            for rule,positions in at.items():
                record={"cohort":cohort,"id":id,"rule":rule,"eligible_points":len(positions),"evaluated":0,
                        "positive_directions":0,"unverifiable":0,"HVP":0,"wall_s":0.}
                for idx,x in enumerate(positions):
                    face=Face(c,x)
                    t=time.perf_counter()
                    try:
                        if face.dim:
                            q=lance(face.product,face.dim,np.random.default_rng(seed_for(id+":trigger:"+str(idx))))
                            record["evaluated"]+=1
                            if confirm(face,q["direction"])["negative"]:
                                record["positive_directions"]+=1
                    except BranchError:
                        record["unverifiable"]+=1
                    record["HVP"]+=face.counts["HVP"]
                    record["wall_s"]+=time.perf_counter()-t
                observed.append(record)
    csvout(P8/"statistics/trigger_analysis.csv",observed)
    for coh in ("cal","val"):
        for name in ("periodic_every_10","small_PG","three_small_decreases","analytic_terminal"):
            v=[x for x in observed if x["cohort"]==coh and x["rule"]==name]
            summaries[coh+":"+name]={k:sum(x[k] for x in v) for k in
                ("eligible_points","evaluated","positive_directions","unverifiable","HVP","wall_s")}
    write_json(P8/"configs/trigger_lock.json",{
       "chosen":"analytic_terminal","evidence":summaries,"calibration_source":"P7 fixed splits, 12+12 hash-subsample",
       "why":"pre-specified terminal-only default. Periodic local curvature cannot certify later terminal failure. No historical regression or new hard endpoint consulted to set thresholds.",
       "stationary_quantities":{"PG_diagonal":"50*pgtol for diagnostic only","stall":"3 normalized decreases <=50*factr*eps for diagnostic only"},
       "no_reference_terminal_or_test_labels":True})
if __name__=="__main__":
    main()

