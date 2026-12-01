"""Paired Seed42 outcomes using the frozen request-group bootstrap."""
from collections import defaultdict,Counter
import math

import numpy as np

from common import ARMS, DATA, PLAN, RUNS, dump, read

OTHERS=("A2","A1","A4","A0","W3")
BINS=("0–32","33–64","65–128","129–256",">256")
VLONG=("V:3","V:4")
ALL_V=tuple(f"V:{i}" for i in range(5))
GROUPS=("A1","A2","A3","A4","A0","W3")


def contrast(a,b):
    rng=np.random.default_rng(PLAN["ci_seed"])
    wa=np.asarray(a,float)
    wb=np.asarray(b,float)
    assert wa.shape==wb.shape and wa.ndim==2 and wa.shape[1]==2
    size=len(wa)
    if not size or not wa[:,1].sum() or not wb[:,1].sum():
        return None
    w=rng.multinomial(size,np.full(size,1/size),size=PLAN["ci_replicates"])
    x=w@wa
    y=w@wb
    keep=(x[:,1]>0)&(y[:,1]>0)
    delta=x[keep,0]/x[keep,1]-y[keep,0]/y[keep,1]
    v=wa[:,0].sum()/wa[:,1].sum()-wb[:,0].sum()/wb[:,1].sum()
    return dict(delta=float(v),ci=np.quantile(delta,[.025,.975]).tolist() if len(delta) else None,
                one_sided_boot=float((np.sum(delta<=0)+1)/(len(delta)+1)),paired_groups=size,
                n=[int(wa[:,1].sum()),int(wb[:,1].sum())])


def point(rows,keys,ci_field):
    vals=[r["bins"][k] for r in rows for k in keys if k in r["bins"]]
    n=sum(v[0] for v in vals)
    return (n, sum(v[ci_field] for v in vals)/n) if n else (0,None)


def endpoint():
    paths={a:(RUNS/a/"step_2000/endpoint_rows.json" if a in ("A1","A2","A3") else DATA/f"endpoint_{a}.json") for a in GROUPS}
    cells={a:read(p) for a,p in paths.items() if p.is_file()}
    statistics={}
    for a,rows in cells.items():
        z={}
        for role in ("U","V"):
            for i in range(5):
                ids=(f"{role}:{i}",)
                z[ids[0]]=dict(n=point(rows,ids,1)[0],accuracy=point(rows,ids,1)[1],
                               top5=point(rows,ids,2)[1],nll=point(rows,ids,3)[1],mrr=point(rows,ids,4)[1])
        for role,keys in (("U:all",tuple(f"U:{i}" for i in range(5))),("V:all",ALL_V),("V:long",VLONG),("PERIOD",("PERIOD",))):
            z[role]=dict(n=point(rows,keys,1)[0],accuracy=point(rows,keys,1)[1],top5=point(rows,keys,2)[1],
                         nll=point(rows,keys,3)[1],mrr=point(rows,keys,4)[1])
        z.update(edge_exact=sum(r["edge_hit"] for r in rows)/sum(r["edge_n"] for r in rows),
                 consecutive=sum(r["consecutive_hit"] for r in rows)/sum(r["consecutive_n"] for r in rows),
                 retrieval_total=sum(r["retrieval_available"][0] for r in rows),
                 retrieval_correct_available=sum(r["retrieval_available"][1] for r in rows))
        statistics[a]=z
    def vector(rows,keys,field):
        return [(sum(r["bins"][k][field] for k in keys if k in r["bins"]),
                 sum(r["bins"][k][0] for k in keys if k in r["bins"])) for r in rows]
    comparisons={}
    if "A3" in cells:
        a=cells["A3"]
        for arm,b in cells.items():
            if arm=="A3":continue
            assert [r["group"] for r in a]==[r["group"] for r in b]
            z={}
            for role,keys in (("V_from129",VLONG),("V_all",ALL_V),("V_to128",ALL_V[:3]),("V_from257",("V:4",))):
                z[role+"_top1"]=contrast(vector(a,keys,1),vector(b,keys,1))
                z[role+"_nll_advantage"]=contrast(vector(b,keys,3),vector(a,keys,3))
            z["edge"]=contrast([(r["edge_hit"],r["edge_n"]) for r in a],[(r["edge_hit"],r["edge_n"]) for r in b])
            comparisons[arm]=z
    return dict(arms=statistics,pairs=comparisons)


def property_aggregate(rows):
    n=len(rows)
    raw=[r for r in rows if r["reasonable"]]
    useful=[r for r in raw if r.get("eform_proxy") is not None]
    err=[abs(r["eform_proxy"]-PLAN["target"]) for r in useful]
    gs=defaultdict(list)
    cs=defaultdict(list)
    for r in useful:
        d=abs(r["eform_proxy"]-PLAN["target"])
        gs[r["target_system"]].append(d)
        cs[r.get("composition","UNAVAILABLE")].append(d)
    mean=lambda v:float(np.mean(v)) if v else None
    group=lambda x:{k:dict(n=len(v),mae=mean(v)) for k,v in x.items()}
    return dict(available=len(useful),reasonable=len(raw),total=n,coverage=len(useful)/len(raw) if raw else 0,
                mae=mean(err),hit_all=sum(v<=.35 for v in err)/n,hit_covered=sum(v<=.35 for v in err)/len(err) if err else None,
                systems=group(gs),compositions=group(cs))


def generation():
    table={}
    arms={}
    for arm in ARMS:
        for d in ("C0","C2"):
            loc=RUNS/arm/d
            if not (loc/"outcomes.json").exists() or not (loc/"cpu_timing.json").exists():
                continue
            rows=read(loc/"outcomes.json")
            proof=read(loc/"matching.json")
            assert len(rows)==PLAN["generation_count"] and [r["candidate_id"] for r in rows]==list(range(len(rows)))
            arms[arm,d]=rows
            mat=np.load(loc/"distances.npz",allow_pickle=False)["p30"]
            valid=mat[np.triu_indices(len(mat),1)]
            valid=valid[np.isfinite(valid)]
            rt=read(loc/"cpu_timing.json")
            st=read(loc/"decode_timing.json")
            dur=st["seconds"]+rt["seconds"]+rt["match_s"]
            n=len(rows)
            nuniq=sum(r["unique"] for r in rows)
            assert nuniq==len(proof["representatives"])
            restored=sum(r["full_reconstruction"] for r in rows)
            syntax=sum(r["syntax_valid"] for r in rows)
            nparser=sum(r["parse_ok"] for r in rows)
            chosen=sum(r["reasonable"] for r in rows)
            nnovel=sum(r["novel_unique"] for r in rows)
            unique_strings=len({r["slices"] for r in rows if r["slices"]})
            old_batch_work=sum(b["calculated_row_tokens"] for b in st["batches"])
            status=dict(Counter(r["status"] for r in rows))
            table[f"{arm}:{d}"]=dict(
                n=n,syntax=syntax,parser=nparser,reconstructed=restored,reasonable=chosen,
                unique=nuniq,novel=nnovel,matched_train=sum(r["training_match"] for r in rows),unique_strings=unique_strings,
                geometry=float(valid.mean()) if len(valid) else None,geo_support=len(mat),
                gpu_s=st["seconds"],recon_s=rt["seconds"],matcher_s=rt["match_s"],tokens_s=old_batch_work/st["seconds"],
                reasonable_unique_per_min=60*nuniq/dur, property=property_aggregate(rows),status=status)
    pairs={}
    for dec in ("C0","C2"):
        if ("A3",dec) not in arms:
            continue
        a=arms["A3",dec]
        for other in OTHERS:
            if (other,dec) not in arms:continue
            b=arms[other,dec]
            assert [r["request_id"] for r in a]==[r["request_id"] for r in b]
            counts=defaultdict(lambda:np.zeros((2,7)))
            n=0
            for rowA,rowB in zip(a,b,strict=True):
                group=rowA["crystal_group"]
                assert group==rowB["crystal_group"]
                slots=counts[group]
                common=all(r["reasonable"] and r.get("eform_proxy") is not None for r in (rowA,rowB))
                for j,r in enumerate((rowA,rowB)):
                    slots[j,:3]+=[r["unique"],r["novel_unique"],1.]
                    if common:
                        slots[j,3:5]+=[abs(r["eform_proxy"]-PLAN["target"]),1]
                    if r["reasonable"]:
                        slots[j,5:]+= [r.get("eform_proxy") is not None,1]
                n+=int(common)
            vec=np.stack(list(counts.values()))
            c={}
            for metric,f,den in (("unique",0,2),("novel",1,2),("proxy_mae_common",3,4),("proxy_coverage",5,6)):
                c[metric]=contrast(vec[:,0,[f,den]],vec[:,1,[f,den]])
            rowa=table[f"A3:{dec}"]
            rowb=table[f"{other}:{dec}"]
            c["coverage_common"]=n
            c["geometry_ratio"]=rowa["geometry"]/rowb["geometry"] if rowa["geometry"] is not None and rowb["geometry"] else None
            c["throughput_ratio"]=rowa["reasonable_unique_per_min"]/rowb["reasonable_unique_per_min"] if rowb["reasonable_unique_per_min"] else None
            pairs[f"{dec}:{other}"]=c
    return dict(arms=table,pairs=pairs)


def gate(e,g):
    checks={}
    ep=e["pairs"].get("A2")
    if ep:
        checks["long_V_top1"]=ep["V_from129_top1"]["delta"]>=.03 and ep["V_from129_top1"]["ci"][0]>0
        checks["long_V_NLL"]=all(e["pairs"][v]["V_from129_nll_advantage"]["delta"]>=.05 and
            e["pairs"][v]["V_from129_nll_advantage"]["ci"][0]>0 for v in ("A2","A0"))
        checks["short_V_NLL"]=ep["V_to128_nll_advantage"]["delta"]>=-.02
        checks["V_very_long_and_all"]=min(ep["V_from257_top1"]["delta"],ep["V_all_top1"]["delta"])>=-.02
        checks["edge_positive"]=ep["edge"]["delta"]>0
    gp=g["pairs"]
    if "C2:A2" in gp and "C2:A0" in gp:
        main=[gp[f"C2:{a}"]["unique"] for a in ("A2","A0")]
        ps=sorted(x["one_sided_boot"] for x in main)
        checks["C2_superiority"]=all(x["delta"]>=.05 and x["ci"][0]>0 for x in main) and ps[0]<=.025 and ps[1]<=.05
    if "C0:A2" in gp:
        checks["C0_noninferior"]=gp["C0:A2"]["unique"]["ci"][0]>=-.02
    if all(f"{d}:{a}" in gp for a in OTHERS for d in ("C0","C2")):
        scores=[gp[f"{d}:{a}"] for a in ("A2","A0") for d in ("C0","C2")]
        checks["novel_and_geometry"]=all(r["novel"]["delta"]>=-.05 and (r["geometry_ratio"] or 0)>=.90 for r in scores)
        checks["property"]=all(r["proxy_mae_common"] is not None and r["proxy_mae_common"]["ci"][1]<=.05
                              for r in scores) and all(g["arms"][f"A3:{d}"]["property"]["coverage"]>=.90 for d in ("C0","C2"))
        checks["throughput"]=all((gp[f"{d}:{a}"]["throughput_ratio"] or 0)>=.90 for a in ("A2","A1") for d in ("C0","C2"))
        checks["mechanistic_ablation"]=all(gp[f"C2:{a}"]["unique"]["delta"]>0 and
            e["pairs"][a]["V_from129_nll_advantage"]["delta"]>0 for a in ("A1","A4"))
    complete=len(e["arms"])==6 and len(g["arms"])==12
    return dict(checks=checks,status=("GO" if all(checks.values()) else "STOP") if complete else "INCOMPLETE")


def main():
    e=endpoint()
    g=generation()
    d=gate(e,g)
    dump(DATA/"analysis.json",dict(endpoint=e,generation=g,decision=d))
    print(d,flush=True)


if __name__=="__main__":
    main()
