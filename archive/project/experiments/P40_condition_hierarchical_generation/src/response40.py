"""Paired generated response using frozen P0, P1, and 3D identity."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import itertools
import time

import joblib
import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from scipy.spatial.distance import jensenshannon

from core40 import *
from features28 import vectorize
from geometry38 import from_file,match,metric,profile
from prefix_graph import PrefixGraph

BOOT=10000


def property_hat(model,r):
    q=float(model.predict(vectorize([{"SLICES":r["slices"]}],"composition"))[0])
    if not np.isfinite(q):
        raise ValueError("Nonfinite frozen P1 response")
    return q


def construct(row):
    s=from_file(row)
    p=profile(s)
    try:
        system=SpacegroupAnalyzer(s,symprec=.1).get_crystal_system()
    except (ValueError,RuntimeError,TypeError):
        system="UNRESOLVED"
    return row["sample_id"],(s,p,system)


def fp_metrics(dist):
    if len(dist)<2:
        return None,None
    x=dist.copy()
    np.fill_diagonal(x,np.inf)
    return float(dist[np.triu_indices(len(dist),1)].mean()),float(x.min(1).mean())


def interval(draws):
    return np.quantile(draws,[.025,.975]).tolist() if len(draws) else None


def weights(rows,label):
    info=defaultdict(list)
    for j,r in enumerate(rows):
        info[r["random_block"]].append(j)
    rng=np.random.default_rng(seed_for("boot",label))
    conf=list(info.values())
    regular=[idx for idx in conf if len(idx)==7]
    short=[idx for idx in conf if len(idx)!=7]
    out=np.zeros((BOOT,len(rows)),dtype=np.int16)
    b=rng.multinomial(len(regular),np.full(len(regular),1/len(regular)),size=BOOT)
    for j,ix in enumerate(regular):
        out[:,ix]=b[:,j,None]
    for ix in short:
        out[:,ix]=1
    return out


def summarizing_pair(values,w):
    x=np.asarray(values,dtype=float)
    ok=np.isfinite(x)
    if not ok.any():
        return dict(n=0,point=None,ci=None)
    hits=EMAIL_REDACTED(float)
    total=EMAIL_REDACTED_to_num(x)
    v=total[hits>0]/hits[hits>0]
    return dict(n=int(ok.sum()),point=float(x[ok].mean()),ci=interval(v))


def scores(rows,goal,mean):
    num=len(rows)
    valid=[r for r in rows if r["reasonable"] and r["eform_proxy"] is not None]
    if valid:
        p0=np.asarray([r["eform_proxy"] for r in valid])
        p1=np.asarray([r["p1"] for r in valid])
        delta0=np.abs(p0-goal)
        delta1=np.abs(p1-goal)
    else:
        p0,p1,delta0,delta1=np.zeros(0),np.zeros(0),np.zeros(0),np.zeros(0)
    avg=lambda a:float(np.mean(a)) if len(a) else None
    return dict(n=num,n_scored=len(valid),reasonable=sum(r["reasonable"] for r in rows),
           reconstructed=sum(r["full_reconstruction"] for r in rows),syntax=sum(r["syntax_valid"] for r in rows),
           p0_mean=avg(p0),p1_mean=avg(p1),p0_sd=float(p0.std()) if len(p0) else None,
           p0_quantiles=np.quantile(p0,[.1,.5,.9]).tolist() if len(p0) else None,
           p0_hit=int((delta0<=.35).sum()),p1_hit=int((delta1<=.35).sum()),
           p0_mae=avg(delta0),p1_mae=avg(delta1),mean_constant_mae=abs(mean-goal),
           formula_distribution=Counter(r["composition"] for r in valid),
           crystal_system_distribution=Counter(r["relaxed_system"] for r in rows if r["reasonable"]),
           proxy_failures=sum(r["reasonable"] for r in rows)-len(valid),
           generation_positions=float(np.mean([r["generated_positions"] for r in rows])),failures=Counter(r["status"] for r in rows))


def main():
    p=read(DATA/"input_design.json")
    manifest=read(DATA/"request_design.json")
    src=read(DATA/"reconstruction_receipt.json")
    raw=read(DATA/"generation_gpu_receipt.json")
    variants={**VALUES,"mean":p["raw_mean"],"zero":0.}
    rec={}
    source={}
    g=prepare_vocab()
    prep=read(DATA/"frozen_inputs.json")
    p1_path=P28/"data/P1.joblib"
    assert prep["shas"][str(p1_path.relative_to(ROOT))]==digest(p1_path)
    predictor=joblib.load(p1_path)
    all_records=[]
    for r in src["stages"]:
        records=sorted(read(HERE/r["outcome"]),key=lambda row:row["index"])
        assert len(records)==128 and [a["request_id"] for a in records]==[b["request_id"] for b in manifest]
        rec[r["mode"],r["label"]]=records
        source[r["mode"],r["label"]]=r
        all_records+=records
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=8) as pool:
        accepted=dict(pool.map(construct,[r for r in all_records if r["reasonable"]],chunksize=8))
    matcher=StructureMatcher(ltol=.2,stol=.3,angle_tol=5)
    unique_rec={}
    profiles={}
    summary={}
    cost={}
    global_class={}
    by_formula=defaultdict(list)
    seen=set()
    t_fingerprint=time.monotonic()-start
    for (mode,lab),rr in rec.items():
        if lab in variants:
            target=variants[lab]
        start=time.monotonic()
        for r in rr:
            r["p1"]=property_hat(predictor,r) if r["reasonable"] else None
            r["eform_proxy"]=r.get("eform_proxy")
            if not r["reasonable"]:
                continue
            sid=r["sample_id"]
            s,fp,sys=accepted[sid]
            r["relaxed_system"]=sys
            comp=s.composition.reduced_formula
            pool=by_formula[comp]
            same_id=next((other for other,k in pool if match(matcher,s,k)),None)
            if same_id is None:
                same_id=sid
                pool.append((sid,s))
            global_class[sid]=same_id
        known={}
        f=[r for r in rr if r["reasonable"]]
        for r in f:
            key=global_class[r["sample_id"]]
            known.setdefault(key,r)
        fps=[accepted[r["sample_id"]][1] for r in known.values()]
        profiles[mode,lab]=fps
        stats=scores(rr,target,p["raw_mean"])
        ds,angle=metric(fps)
        geo,nearest=fp_metrics(ds)
        stats.update(unique=len(known),geo=geo,within_pool_nearest=nearest,unique_classes=list(known))
        summary[f"{mode}:{lab}"]=stats
        B=next(x for x in raw["arms"] if x["mode"]==mode and x["label"]==lab)
        gpu_s=sum(b["seconds"] for b in B["batches"])
        cpu=source[mode,lab]
        match_s=time.monotonic()-start
        cost[f"{mode}:{lab}"]=dict(gpu_s=gpu_s,gpu_forwards=sum(x["physical_forwards"] for x in B["batches"]),
            sampler_parser_seconds=sum(x["parser_seconds"] for x in B["batches"]),cpu_parser_s=cpu["parser_s"],
            ciftask_service_s=cpu["reconstruction_s"],cpu_wall_s=cpu["cpu_wall"],matching_s=match_s,
            unique_per_minute=60*len(known)/(gpu_s+cpu["cpu_wall"]+match_s))
        unique_rec[mode,lab]=known
    w=weights(manifest,"normal")
    pairs={}
    for mode in MODES:
        arms=[("T05","T20"),("T15","T20"),("T10","T15"),("T05","T10"),("mean","T10"),("zero","T10")]
        for high,low in arms:
            A,B=rec[mode,high],rec[mode,low]
            ln=(mode,low)
            hn=(mode,high)
            D,_=metric(profiles[hn],profiles[ln])
            near=(D.min(axis=0).mean()+D.min(axis=1).mean())/2
            AA=summary[f"{mode}:{high}"]["formula_distribution"]
            BB=summary[f"{mode}:{low}"]["formula_distribution"]
            comps=sorted(set(AA)|set(BB))
            jscomp=float(jensenshannon([AA[k] for k in comps],[BB[k] for k in comps]))
            SS=sorted(set(summary[f"{mode}:{high}"]["crystal_system_distribution"])|
                      set(summary[f"{mode}:{low}"]["crystal_system_distribution"]))
            ca=summary[f"{mode}:{high}"]["crystal_system_distribution"]
            cb=summary[f"{mode}:{low}"]["crystal_system_distribution"]
            jssym=float(jensenshannon([ca[k] for k in SS],[cb[k] for k in SS]))
            dr=[]
            for a,b in zip(A,B,strict=True):
                assert all(a[key]==b[key] for key in ("request_id","seed","target_system"))
                good=a["reasonable"] and b["reasonable"]
                equal=None
                d=None
                sf=None
                if good:
                    sa,fa,_=accepted[a["sample_id"]]
                    sb,fb,_=accepted[b["sample_id"]]
                    equal=match(matcher,sa,sb)
                    ds,_=metric([fa],[fb])
                    d=float(ds[0,0])
                    sf=sa.composition.reduced_formula==sb.composition.reduced_formula
                q0,q1=a["eform_proxy"],b["eform_proxy"]
                comp_delta=a["p1"]-b["p1"] if good else None
                delta=q0-q1 if good and q0 is not None and q1 is not None else None
                dr.append(dict(request_id=a["request_id"],high=a["sample_id"],low=b["sample_id"],mode=mode,
                    both_reasonable=good,string_same=bool(a["slices"] and a["slices"]==b["slices"]),
                    both_have_slices=bool(a["slices"] and b["slices"]),structure_same=equal,formula_same=sf,geometry=d,
                    p0=delta,p1=comp_delta,residual=delta-comp_delta if delta is not None else None,
                    p0_same_formula=delta if sf else None,validity_delta=int(a["reasonable"])-int(b["reasonable"])))
            kv={key:summarizing_pair([r[key] for r in dr],w) for key in ("p0","p1","residual","p0_same_formula","validity_delta","geometry")}
            kv.update(n=len(dr),both_reasonable=sum(r["both_reasonable"] for r in dr),
                      structure_same=sum(r["structure_same"] is True for r in dr),same_formula=sum(r["formula_same"] is True for r in dr),
                      string_same=sum(r["string_same"] for r in dr),both_readable=sum(r["both_have_slices"] for r in dr),
                      composition_JS_distance=jscomp,crystal_system_JS_distance=jssym,nearest_crosspool=float(near),
                      absolute_target_gap=variants[high]-variants[low])
            tag=f"{mode}_{high}_minus_{low}"
            pairs[tag]=kv
            csv_out(DATA/"paired"/f"{tag}.csv",dr)
    curve={}
    ablate={}
    labs=list(VALUES)
    for mode in MODES:
        xx=np.array(list(VALUES.values()))
        slopes=defaultdict(list)
        strict_count=0
        for i in range(128):
            records=[rec[mode,k][i] for k in labs]
            arr=np.array([r["eform_proxy"] if r["reasonable"] else None for r in records],dtype=float)
            cp=np.asarray([r["p1"] for r in records],dtype=float)
            keep=np.isfinite(arr)
            strict_count+=int(keep.all())
            for label, vector in (("P0",arr),("P1_on_P0_complete",cp),("P0_minus_P1",arr-cp)):
                if keep.sum()<2:
                    slopes[label].append(None)
                else:
                    slopes[label].append(float(np.polyfit(xx[keep],vector[keep],1)[0]))
        curve[mode]={"per_request_slopes":{a:summarizing_pair(b,w) for a,b in slopes.items()},"all_four_scored":strict_count}
        options={}
        scored=[]
        for i in range(128):
            j=i%4
            k=(j+1+seed_for("condition-swap",i//4)%3)%4
            for ref,key in (("nominal",labs[j]),("mean","mean"),("zero","zero"),("shuffled",labs[k])):
                row=rec[mode,key][i]
                want=VALUES[labs[j]]
                e0=row["eform_proxy"]
                good=row["reasonable"] and e0 is not None
                scored.append(dict(mode=mode,view=ref,request=row["request_id"],nominal_target=want,used_input=variants[key],
                                   source_sample=row["sample_id"],good=good,reasonable=row["reasonable"],
                                   P0=e0,abs_error=abs(e0-want) if good else None,hit=int(good and abs(e0-want)<=.35)))
        for label in ("nominal","mean","zero","shuffled"):
            d=[r for r in scored if r["view"]==label]
            e=[r["abs_error"] for r in d if r["abs_error"] is not None]
            options[label]=dict(n=len(d),scored=len(e),reasonable=sum(r["reasonable"] for r in d),
                p0_mae=float(np.mean(e)) if e else None,hits=sum(r["hit"] for r in d))
        ablate[mode]=options
        csv_out(DATA/f"{mode}_ablation_factorial_view.csv",scored)
    p39=P38/"data/historical_structure_geometry.csv"
    table=[]
    for r in all_records:
        t=dict(sample_id=r["sample_id"],mode=r["mode"],case=r["target_label"],request_id=r["request_id"],seed=r["seed"],
               reasonable=r["reasonable"],reconstructed=r["full_reconstruction"],p0=r.get("eform_proxy"),p1=r["p1"],
               structure_match_class=global_class.get(r["sample_id"]),failure=r["status"],computed_system=r.get("relaxed_system"),
               data_path=r.get("structure_json"),raw_slices=r["slices"])
        table.append(t)
    csv_out(DATA/"all_request_outcomes.csv",table)
    q=pairs["C2_T05_minus_T20"]
    decision=bool(q["p0"]["point"] is not None and q["p0"]["point"]>=.10 and q["p0"]["ci"][0]>0 and
                  q["residual"]["point"] is not None and q["residual"]["point"]>0 and q["residual"]["ci"][0]>0)
    dump(DATA/"generation_response.json",dict(summary=summary,pairs=pairs,curves=curve,ablations=ablate,
           primary_structure_control=decision,throughput=cost,fingerprint_wall_seconds=t_fingerprint))
    print("P40 P0 paired",q["p0"],"residual",q["residual"],"structure gate",decision,flush=True)


if __name__=="__main__":
    main()
