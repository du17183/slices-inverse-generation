"""Matched budget and independent-unit summaries for the two P34 tracks."""
from collections import defaultdict,Counter
from pathlib import Path
import warnings
from time import monotonic

import numpy as np
from analysis30 import hit,Structures
from io34 import HERE,DATA,A,B,read,rows,dump,csv_out,rng,digest
from mrt_stats32 import per_methods


def paired_map(source):
    reference=np.random.default_rng(3411222026)
    by={(r["basis"],r["method"],r["pool"]):r for r in source}
    keys=sorted({r["pool"] for r in source})
    eval_=("occupied","geometry","nearest","clusters","output_count","reasonable","all_structural_uniques","unique_per_min")
    comparisons={}
    for basis in ("candidate","token","wall"):
        comparisons[basis]={}
        for arm in ("Q4","Q5"):
            for base in ("Q0","Q1","Q2","Q3"):
                obs={}
                for key in eval_:
                    p=[(by[basis,arm,i].get(key),by[basis,base,i].get(key)) for i in keys]
                    v=np.asarray([a-b for a,b in p if a is not None and b is not None],dtype=float)
                    if len(v)==0:
                        continue
                    interval=np.quantile(reference.choice(v,(A["bootstrap"],len(v)),replace=True).mean(1),[.025,.975])
                    obs[key]=dict(mean=float(v.mean()),ci95=interval.tolist(),paired=v.tolist(),independent_pools=len(v))
                comparisons[basis][f"{arm}-{base}"]=obs
    summary={}
    for basis in ("candidate","token","wall"):
        summary[basis]={}
        for a in ("Q0","Q1","Q2","Q3","Q4","Q5"):
            lot=[by[basis,a,k] for k in keys]
            summary[basis][a]={key:float(np.mean([r[key] for r in lot if r.get(key) is not None]))
                               for key in (*eval_,"all_occupied","all_novel","novel","requests","canonical_count")
                               if any(r.get(key) is not None for r in lot)}
            summary[basis][a]["quality_rate"]=sum(r["reasonable"] for r in lot)/sum(r["requests"] for r in lot)
    growth={}
    mutation={}
    for method in ("fresh","Q4","Q5"):
        growth[method]={}
        mutation[method]={}
        for k in keys:
            root=HERE/"runs/map"/k/method
            r=read(root/"rounds.json")
            log=read(root/"archive.json")
            d=Counter(e["reason"] for e in log["events"])
            growth[method][k]=[q["archive_size"] for q in r]
            parents=[x for batch in r for x in batch["selection"]]
            mutation[method][k]=dict(reasons=dict(d),new_elites=len(log["cells"]),
                prefixes=len([r for r in parents if not r["fallback"]]),
                prefix_average=float(np.mean([x["prefix_tokens"] for x in parents])) if parents else 0,
                admitted_candidates=len(log["all_structural_ids"]))
    summary_=summary["candidate"]
    qd_stop=all(summary_[arm]["quality_rate"]-summary_["Q0"]["quality_rate"]<A["downstream_min_quality_difference_pp"]/100 or
                summary_[arm]["occupied"]<=max(summary_[x]["occupied"] for x in ("Q1","Q2")) or
                summary_[arm]["all_structural_uniques"]<=summary_["Q0"]["all_structural_uniques"] or
                summary_[arm].get("geometry",0)<=max(summary_[x].get("geometry",0) for x in ("Q1","Q2"))
                for arm in ("Q4","Q5"))
    return dict(summary=summary,contrasts=comparisons,growth=growth,mutation=mutation,
                decision="STOP" if qd_stop else "CONDITIONAL GO",conditioning_pools=len(keys),model_seeds=1)


def grpo():
    base=HERE/"runs/grpo"
    data={(a,m):read(base/a/"evaluation"/f"{m}_outcomes.json") for a in ("R0","R1","R2","R3") for m in ("C0","C2")}
    s=Structures(sum(data.values(),[]))
    z={}
    for (a,m),r in data.items():
        val=[x for x in r if x["reasonable"]]
        mt=monotonic()
        unique,novel,composition,geometry=s.collect(val)
        matcher_s=monotonic()-mt
        errors=[abs(x["eform_proxy"]-x["condition"]["formation_energy_per_atom"]) for x in val if "eform_proxy" in x]
        timing=[x for x in rows(base/a/"evaluation/batch_metrics.csv") if x["decoder"]==m]
        gp=sum(float(x["wall_s"]) for x in timing)
        service=sum(x.get("wall_s") or 0 for x in r)
        e2e=read(base/a/"evaluation"/f"{m}_clock.json")["generation_and_reconstruction_wall_s"]+matcher_s
        z[f"{a}:{m}"]=dict(n=len(r),reasonable=len(val),unique=len(unique),unique_ids=unique,novel_unique=len(novel),novel_ids=novel,
             structural_distance=geometry,composition_distance=composition,property_mae=float(np.mean(errors)) if errors else None,
             proxy_denominator=len(errors),hits=sum(map(hit,r)),reconstructed=sum(x["full_reconstruction"] for x in r),
             syntax=sum(x["syntax_valid"] for x in r),parse=sum(x["parse_ok"] for x in r),
             geometry_pass_count=len(val),gpu_s=gp,serial_cpu_recon_service_s=service,
             unique_per_serial_minute=60*len(unique)/(gp+service),
             unique_per_generation_minute=60*len(unique)/gp,matched_wall_s=e2e,matcher_s=matcher_s,
             unique_per_pipeline_minute=60*len(unique)/e2e,
             actual_mean_eos=float(np.mean([x["first_eos"] for x in r if x["first_eos"] is not None])),
             composition_count=list(Counter(x["composition"] for x in val).most_common(10)),
             systems=dict(Counter(x["target_system"] for x in val)),
             categories=dict(Counter(x["status"] for x in r)))
    a={(f"M{k[1:]}",m):v for (k,m),v in data.items()}
    b={f"M{k[1:]}":v for k,v in z.items()}
    comp=per_methods(a,b,s)
    for v in comp.values():
        v["contrasts"]={k.replace("M","R"):r for k,r in v["contrasts"].items()}
    tests={}
    for mode in ("C0","C2"):
        rr=comp[mode]["contrasts"]
        pilot=z[f"R3:{mode}"]
        u={}
        for baseline in ("R0","R1","R2"):
            bm=z[f"{baseline}:{mode}"]
            delta=rr[f"R3-{baseline}"]
            u[baseline]=dict(
                up=(pilot["unique"]-bm["unique"]>=B["min_unique_gain"] and delta["unique"]["ci95"][0]>0),
                retention=pilot["structural_distance"]>=B["geometry_retention"]*bm["structural_distance"],
                hit=pilot["hits"]>=bm["hits"]-B["hit_loss_pp"],
                no_severe_loss=pilot["unique"]>=bm["unique"]-5)
        tests[mode]=u
    primary=any(all(t[ref]["up"] for ref in ("R1","R2")) for t in tests.values())
    guard=all(all(t[k]["retention"] and t[k]["hit"] and t[k]["no_severe_loss"] for k in t) for t in tests.values())
    result="CONDITIONAL GO" if primary and guard else "STOP"
    return dict(metrics=z,contrasts=comp,checks=tests,status=result)

def equivalents():
    from archive34 import load_struct,Reference
    from descriptor34 import Descriptor,vector
    from mbr28 import fingerprint
    from io34 import P31
    desc=Descriptor(read(DATA/"behavior_pca.json"))
    path=P31/"data/pool_manifest.json"
    raw={r["sample_id"]:r for r in read(P31/"data/p30_request_index.json")}
    ref=Reference()
    out=[]
    for p in read(path):
        if p["decoder"]!="C2":
            continue
        for e in p["duplicates"]:
            a,b=(raw[e[k]] for k in ("sample_id","representative"))
            if a["slices"]==b["slices"]:
                continue
            x,y=map(load_struct,(a,b))
            x0,x1=[desc.position(vector(fingerprint(q))) for q in (x,y)]
            c0,c1=[desc.cell(u) for u in (x0,x1)]
            out.append(dict(example=e,matched=bool(ref.fit(x,y)),same=c0==c1,adjacent=max(abs(i-j) for i,j in zip(c0,c1))<=1,
                            difference=float(np.linalg.norm(x0-x1))))
    dump(DATA/"actual_multiview_pairs.json",out)

def main():
    if not (DATA/"actual_multiview_pairs.json").is_file():
        equivalents()
    map_file=DATA/"map_pilot.json"
    if map_file.is_file() and not (DATA/"map_stats.json").is_file():
        dump(DATA/"map_stats.json",paired_map(read(map_file)["statistics"]))
    if (DATA/"grpo_pilot_receipt.json").is_file():
        dump(DATA/"grpo_stats.json",grpo())
    print("P34 summaries complete",flush=True)

if __name__=="__main__":
    main()
