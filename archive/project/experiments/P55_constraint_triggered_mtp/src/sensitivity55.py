"""Prespecified high-pressure control ladder plus a seed-fixed-effect check."""
import numpy as np

from common55 import DATA,ROLES,SEEDS,dump,load
from stat55 import block,normalize,onehot,read_unit,ridge_free_cluster,compare,SEED0

def main():
    rows={}
    pooled=[]
    for seed in SEEDS:
        val=read_unit(seed,"A_val")
        t=load(DATA/f"teacher_{seed}.json")
        metric=val["metrics"];y=val["delta"];group=val["group"]
        hi=metric["M1_r"]>t["thresholds"][1]
        phase=onehot(val["phase"]);role=onehot(val["role"])
        length=normalize(block(val["span"],val["index"],val["index"]/val["span"]))
        typ=normalize(block(phase,role))
        def fit(*control):
            return ridge_free_cluster(y,block(hi,*control),group)
        by_role={}
        for i,name in enumerate(ROLES[:-1]):
            keep=val["role"]==i
            by_role[name]=compare(y,keep&hi,keep&~hi,group,SEED0+seed)[0]
        exclude=~np.isin(val["role"],[ROLES.index(x) for x in ("U","V","EOS")])
        by_role["excluding_U_V_EOS"]=compare(y,exclude&hi,exclude&~hi,group,SEED0+seed)[0]
        rows[seed]=dict(raw=fit(),
                 phase_only=fit(phase),roles_and_phase=fit(typ),length_only=fit(length),
                 role_phase_length=fit(typ,length),full=t["models"]["active_full"],
                 by_role=by_role,n_top1=sum(metric["M1_top1_blocked"]).item())
        pooled.append((y,group,hi,typ,length,np.full(len(y),seed)))
    y,g,hi,typ,length,s=(np.concatenate(part) for part in zip(*pooled,strict=True))
    pool=ridge_free_cluster(y,block(hi,typ,length,onehot(s)),g)
    dump(DATA/"high_pressure_sensitivity.json",dict(by_seed=rows,fixed_seed_effects=pool,
          interpretation="pooled across repeated crystal groups using group clustered interval; observed seed effects only"))
    print("high pressure sensitivity PASS",flush=True)

if __name__=="__main__":
    main()
