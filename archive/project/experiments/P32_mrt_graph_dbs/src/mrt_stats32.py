"""Structure-group paired summaries and guard decisions for the fixed-seed pilot."""
from collections import defaultdict,Counter
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist
from analysis30 import Structures,hit,summarize
from io32 import DATA,HERE,M,csv_out,dump,read,rows,seed

ARMS=("M0","M1","M2","M3")
DECS=("C0","C2")
REPS=4000


def clusters(records,matcher):
    parent={r["candidate_id"]:r["candidate_id"] for r in records}

    def root(i):
        while i!=parent[i]:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i

    groups=defaultdict(list)
    for r in records:
        if r["reasonable"]:
            s=matcher.profile(r)[0]
            i=r["candidate_id"]
            bank=groups[r["composition"]]
            for j,p in bank:
                if root(i)!=root(j) and matcher.match.fit(s,p) and matcher.match.fit(p,s):
                    parent[max(root(i),root(j))]=min(root(i),root(j))
            bank.append((i,s))
    return [root(i) for i in sorted(parent)]


def interval(x):
    ok=np.isfinite(x)
    if not ok.any():
        return [None,None]
    return list(map(float,np.quantile(x[ok],[.025,.975])))


def per_methods(records,stats,matcher):
    prepared={}
    for mode in DECS:
        rr={a:sorted(records[a,mode],key=lambda r:r["candidate_id"]) for a in ARMS}
        assert all(len(r)==100 for r in rr.values())
        assert all((a["candidate_id"],a["condition"],a["rng_seed"],a["target_system"])==
                   (b["candidate_id"],b["condition"],b["rng_seed"],b["target_system"])
                   for a in rr["M0"] for b in (rr["M1"][a["candidate_id"]],rr["M2"][a["candidate_id"]],rr["M3"][a["candidate_id"]]))
        membership=clusters(sum(rr.values(),[]),matcher)
        order=np.asarray(sorted(set(membership)))
        count=np.random.default_rng(seed("crystal_groups",mode)).multinomial(len(order),np.full(len(order),1/len(order)),size=REPS)
        w=count[:,np.searchsorted(order,membership)]
        paired={}
        for arm,run in rr.items():
            summary=stats[f"{arm}:{mode}"]
            ids=set(summary["unique_ids"])
            uniq_indices=[i for i,row in enumerate(run) if row["sample_id"] in ids]
            total=w.sum(-1)
            keys={
                "reasonable": np.asarray([r["reasonable"] for r in run]),
                "unique":np.asarray([r["sample_id"] in ids for r in run]),
                "novel_unique":np.asarray([r["sample_id"] in summary["novel_ids"] for r in run]),
                "hit":np.asarray(list(map(hit,run))),
                "reconstructed":np.asarray([r["full_reconstruction"] for r in run]),
            }
            paired[arm]={k:(float(np.mean(y)),EMAIL_REDACTED(y,dtype=float)/total) for k,y in keys.items()}
            err=np.array([abs(r["eform_proxy"]-r["condition"]["formation_energy_per_atom"])
                          if r["reasonable"] and "eform_proxy" in r else np.nan for r in run],dtype=float)
            denomin=EMAIL_REDACTED(err).astype(float)
            paired[arm]["property_mae"]=(summary["property_mae"],
                np.divide(EMAIL_REDACTED_to_num(err),denomin,out=np.full(len(w),np.nan),where=denomin>0))
            if len(uniq_indices)>1:
                f,c,v=map(np.asarray,zip(*(matcher.profile(run[i])[2] for i in uniq_indices),strict=True))
                sim=np.clip(.75*(f@f.T)+.15*(c@c.T)+.10*np.exp(-abs(np.log(v[:,None])-np.log(v[None,:]))),0,1)
                distance=1.-sim
                np.fill_diagonal(distance,0)
                m=w[:,uniq_indices].astype(float)
                num=((m@distance)*m).sum(-1)
                den=m.sum(-1)**2-(m*m).sum(-1)
                paired[arm]["diversity"]=(summary["structural_distance"],
                    np.divide(num,den,out=np.full(len(m),np.nan),where=den>0))
            else:
                paired[arm]["diversity"]=(None,np.full(REPS,np.nan))
        contrast={}
        for a,b in (("M1","M0"),("M2","M0"),("M3","M0"),("M3","M1"),("M3","M2")):
            item={}
            for key,(val,dist) in paired[a].items():
                alt,dist1=paired[b][key]
                effect=val-alt if val is not None and alt is not None else None
                item[key]=dict(diff=effect,relative=(effect/alt if effect is not None and alt else None),ci95=interval(dist-dist1))
            contrast[f"{a}-{b}"]=item
        prepared[mode]=dict(request_cluster_count=len(order),cluster_sizes=dict(Counter(membership)),bootstrap_reps=REPS,contrasts=contrast)
    return prepared


def evaluate():
    root=HERE/"runs/pilot"
    data={a:read(root/a/"outcomes.json") for a in ARMS}
    frame={(a,m):[r for r in data[a] if r["arm"]==m] for a in ARMS for m in DECS}
    matcher=Structures(sum(data.values(),[]))
    stats={}
    for a,m in frame:
        f=frame[a,m]
        z=summarize(f,matcher)
        t=[r for r in rows(root/a/"generation_batches.csv") if r["decoder"]==m]
        gpu=sum(float(r["wall_s"]) for r in t)
        ns=sum(float(r["mask_cpu_s"])+float(r["update_cpu_s"]) for r in t)
        z.update(generation_wall_s=gpu,parser_cpu_overheads_s=ns,
                  physical_forwards=sum(int(r["physical_steps"]) for r in t),
                  calculated_row_tokens=sum(int(r["calculated_row_tokens"]) for r in t),
                  speed_tokens=sum(int(r["calculated_row_tokens"]) for r in t)/gpu,
                  length_percentiles=np.quantile([r["first_eos"] for r in f if r["first_eos"] is not None],[.1,.5,.9]).tolist(),
                  hit_over_reasonable=z["hits"]/z["reasonable"] if z["reasonable"] else None,
                  unique_per_serial_service_min=60*z["unique"]/(gpu+z["cpu_wall_sum"]),
                  unique_per_generate_min=60*z["unique"]/gpu)
        stats[f"{a}:{m}"]=z
    diffs=per_methods(frame,stats,matcher)
    gates={}
    for m,p in diffs.items():
        m3=stats[f"M3:{m}"]
        against={b:p["contrasts"][f"M3-{b}"] for b in ("M0","M1","M2")}
        gates[m]=dict(unique_gain={k:((m3["unique"]-stats[f"{k}:{m}"]["unique"])>=M["min_primary_unique_gain"] and
                      v["unique"]["ci95"][0]>0) for k,v in against.items()},
                      retention={k:m3["structural_distance"] is not None and stats[f"{k}:{m}"]["structural_distance"] is not None and
                         m3["structural_distance"]>=M["min_geometry_retention"]*stats[f"{k}:{m}"]["structural_distance"] for k in against},
                      hit={k:m3["hits"]>=stats[f"{k}:{m}"]["hits"]-M["max_formation_hit_loss_pp"] for k in against})
    dump(DATA/"mrt_pilot_analysis.json",dict(metrics=stats,paired=diffs,gate=gates))
    print("P32 MRT aggregate",gates,flush=True)


if __name__=="__main__":
    evaluate()
