"""Compare probability, Best-of-N, DMBR and weighted medoids on immutable pools."""
from collections import defaultdict
from itertools import combinations
import math
import os
from pathlib import Path
import time

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from scipy.special import softmax
from sklearn.linear_model import Ridge

from io28 import HERE,ROOT,P26,PLAN,MODES,CENTER,HALF,rows,read,dump,csv_out,digest
from features28 import base,atom_header
from proxy_audit28 import metric,conformal,category,confidence


def calibrate_second_proxy():
    req=read(HERE/"data/chgnet_requests.json")
    raw=rows(HERE/"data/chgnet_raw_cpu.csv")
    d={r["id"]:r for r in raw}
    assert len(d)==len(req)
    assert len({r["id"] for r in req})==len(req)
    valid=[r for r in req if d[r["id"]]["raw"]!="" and math.isfinite(float(d[r["id"]]["raw"]))]
    cal=[r for r in valid if r["cohort"]=="calibration"]
    train=sorted(cal,key=lambda r:r["id"])
    cut=max(1,len(train)//3)
    cover_fit=train[:cut]
    ref_fit=train[cut:]
    def feat(items):
        return np.array([base(r["slices"].split(),"composition")[:-2] for r in items])
    def yraw(items):
        return np.array([float(d[r["id"]]["raw"]) for r in items])
    offsets=Ridge(alpha=.12,fit_intercept=True)
    offsets.fit(feat(ref_fit),yraw(ref_fit)-np.array([r["energy"] for r in ref_fit]))
    def eform(items):
        return (yraw(items)-offsets.predict(feat(items))).tolist()
    ci=conformal([abs(p-r["energy"]) for p,r in zip(eform(cover_fit),cover_fit,strict=True)])
    val=[r for r in valid if r["cohort"]=="validation"]
    pred=[]
    for p,r in zip(eform(val),val,strict=True):
        pred.append(dict(group=r["id"],target=r["energy"],estimate=p,lower_80=p-ci,upper_80=p+ci,
                         abs_error=abs(p-r["energy"])))
    near=[r for r in pred if abs(r["target"]-CENTER)<=HALF]
    metrics={"all":metric(pred),"true_near":metric(near)}
    refs=rows(HERE/"data/predictor_validation_rows.csv")
    comp={}
    for name in ("P1","P2"):
        m={r["group"]:r for r in refs if r["model"]==name}
        t=[r for r in pred if r["group"] in m]
        comp[name]=confidence([r["abs_error"] for r in t],[float(m[r["group"]]["abs_error"]) for r in t])
    g=PLAN["proxy_gate"]
    ok=len(pred)==238 and metrics["true_near"]["n"]>=g["min_near_pairs"] and (
        metrics["true_near"]["mae"]<=g["require_near_mae_at_most"] and
        metrics["true_near"]["coverage_80"]>=g["require_near_80pct_coverage_at_least"] and all(v[2]<0 for v in comp.values()))
    generated=[r for r in valid if r["cohort"]=="generated"]
    output={r["id"]:p for r,p in zip(generated,eform(generated),strict=True)}
    csv_out(HERE/"data/chgnet_calibration_validation.csv",pred)
    summary=dict(calibration_offset_groups=len(ref_fit),coverage_calibration_groups=len(cover_fit),
         reference_fit_group_ids=[r["id"] for r in ref_fit],interval_cal_group_ids=[r["id"] for r in cover_fit],
         elem_offset_coefficients=offsets.coef_.tolist(),offset_intercept=float(offsets.intercept_),conformal_radius_ev=ci,
         metrics=metrics,delta_to_simple_baselines=comp,pass_gate=ok,missing_expected=len(req)-len(valid))
    dump(HERE/"data/chgnet_calibration.json",summary)
    return output,summary


def fingerprint(s):
    st=s.get_primitive_structure(tolerance=.25).get_reduced_structure()
    df=[float(r.nn_distance) for ns in st.get_all_neighbors(6) for r in ns]
    h=np.histogram(df,bins=np.linspace(0,6,25))[0].astype(float)
    raw=np.zeros(118)
    for el,q in st.composition.element_composition.items():
        raw[el.Z-1]=q
    normalize=lambda q:q/max(1e-10,np.linalg.norm(q))
    return normalize(h),normalize(raw),st.volume/len(st)


def similarity(sa,sb):
    rdf_a,el_a,v_a=sa
    rdf_b,el_b,v_b=sb
    return float(np.clip(.75*(rdf_a@rdf_b)+.15*(el_a@el_b)+.10*math.exp(-abs(math.log(v_a/v_b))),0,1))


def geometry(rows_,known,matcher):
    n=len(rows_)
    structures=[Structure.from_dict(read(ROOT/r["endpoint_json"])) for r in rows_]
    fingerprints=[fingerprint(s) for s in structures]
    sim=np.eye(n)
    parent=list(range(n))
    def find(i):
        while parent[i]!=i:
            i=parent[i]
        return i
    for i,j in combinations(range(n),2):
        a,b=structures[i],structures[j]
        eq=(a.composition.reduced_formula==b.composition.reduced_formula and matcher.fit(a,b) and matcher.fit(b,a))
        if eq:
            u,v=sorted((find(i),find(j)))
            parent[v]=u
        sim[i,j]=sim[j,i]=1.0 if eq else min(.999999,similarity(fingerprints[i],fingerprints[j]))
    for i,(r,s) in enumerate(zip(rows_,structures,strict=True)):
        r["structure_group_id"]=f"{r['arm']}:equal:{find(i):03d}"
        r["novel_to_P14_train"]=not any(matcher.fit(x,s) and matcher.fit(s,x) for x in known[s.composition.reduced_formula])
        r["formula"]=s.composition.reduced_formula
        r["elements"]=sorted(e.symbol for e in s.composition.elements)
    return sim


def mbr_expected(sim,w):
    r=sim.copy()
    np.fill_diagonal(r,0.0)
    denom=1-np.asarray(w)
    return (r@w)/np.maximum(1e-15,denom)


def dmbr_greedy(viable,quality,similarity,size,penalty):
    chosen=[]
    for _ in range(size):
        def gain(i):
            if not chosen:
                return quality[i]/size
            return quality[i]/size-2*penalty*float(similarity[i,chosen].sum())/(size*(size-1))
        chosen.append(max((i for i in viable if i not in chosen),key=lambda i:(gain(i),-i)))
    return chosen


def dmbr_improve(selected,viable,quality,sim,penalty):
    k=len(selected)
    if k==1:
        return selected
    def obj(t):
        return float(quality[t].mean()-penalty*(sim[np.ix_(t,t)].sum()-k)/(k*(k-1)))
    best=list(selected)
    for _ in range(20):
        base=obj(best)
        alternative,best_gain=None,1e-10
        for victim in list(best):
            sub=[i for i in best if i!=victim]
            for j in viable:
                if j in best:
                    continue
                current=sub+[j]
                gain=obj(current)-base
                if gain>best_gain:
                    alternative,best_gain=current,gain
        if alternative is None:
            break
        best=alternative
    return best


def medoids(sim,w,viable,k):
    dist=1-sim
    cur=np.full(len(sim),np.inf)
    selected=[]
    for _ in range(k):
        chosen=min((i for i in viable if i not in selected),key=lambda i:(float(np.minimum(cur,dist[i])@w),i))
        selected.append(chosen)
        cur=np.minimum(cur,dist[chosen])
    for _ in range(20):
        base=float(np.min(dist[selected],axis=0)@w)
        winner=None
        for first in selected:
            rem=[x for x in selected if x!=first]
            cur=np.min(dist[rem],axis=0) if rem else np.full(len(sim),np.inf)
            for j in viable:
                if j in selected:
                    continue
                new=float(np.minimum(cur,dist[j])@w)
                if new<base-1e-10:
                    base,winner=new,rem+[j]
        if winner is None:
            break
        selected=winner
    return selected


def dedup_ranking(order,pool,k):
    take=[]
    unique=set()
    for i in order:
        key=pool[i]["structure_group_id"]
        if key not in unique:
            take.append(i)
            unique.add(key)
        if len(take)==k:
            break
    return take


def evaluate_set(chosen,pool,sim):
    p=[pool[k] for k in chosen]
    e0=[abs(r["proxy_formation"]-CENTER) for r in p if r["proxy_formation"] is not None]
    e3=[abs(r["independent_formation"]-CENTER) for r in p if r.get("independent_formation") is not None]
    ed=[1-len(set(x["elements"]) & set(y["elements"]))/len(set(x["elements"]) | set(y["elements"]))
          for x,y in combinations(p,2)]
    new={r["structure_group_id"] for r in p if r["novel_to_P14_train"]}
    avg=lambda x:float(np.mean(x)) if len(x) else None
    return dict(n_selected=len(chosen),group_unique=len({r["structure_group_id"] for r in p}),
          compositions=len({r["formula"] for r in p}),novel_to_train=len(new),reasonable=len(p),
          mean_pair_distance=avg([1-sim[i,j] for i,j in combinations(chosen,2)]),element_jaccard=avg(ed),
          P0_n=len(e0),P0_mae=avg(e0),P0_hits=sum(x<=HALF for x in e0),
          CHG_n=len(e3),CHG_mae=avg(e3),CHG_hits=sum(x<=HALF for x in e3),
          sample_ids="|".join(r["sample_id"] for r in p))


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    started=time.monotonic()
    p0=read(HERE/"data/proxy_audit.json")
    source=HERE/"data/locked_candidate_pool.json"
    pool=read(source)
    p3,second=calibrate_second_proxy()
    assert len(pool)==128
    by=defaultdict(list)
    known=defaultdict(list)
    matcher=StructureMatcher(ltol=.2,stol=.3,angle_tol=5)
    viable_compositions={Structure.from_dict(read(ROOT/r["endpoint_json"])).composition.reduced_formula
                         for r in pool if r["valid"]}
    for r in rows(P26/"reports/P26_dataset_A_manifest.csv"):
        if r["Split"]=="train" and r["Composition"] in viable_compositions:
            known[r["Composition"]].append(Structure.from_str(r["CIF"],fmt="cif"))
    for r in pool:
        if r["valid"]:
            r["independent_formation"]=p3.get(r["sample_id"])
            if not second["pass_gate"]:
                r["independent_formation_diagnostic_only"]=r.pop("independent_formation")
        by[r["arm"]].append(r)
    facts={}
    ledger=[]
    for dec in MODES:
        valid=[r for r in by[dec] if r["valid"]]
        sim=geometry(valid,known,matcher)
        n=len(valid)
        facts[dec]=dict(raw=len(by[dec]),valid=n,geometry_groups=len({r["structure_group_id"] for r in valid}),
                        P0_finite=sum(r["proxy_formation"] is not None for r in valid),
                        CHG_finite_for_evaluation=sum(r.get("independent_formation") is not None for r in valid))
        if n<PLAN["mbr_structural_min_valid"] or facts[dec]["geometry_groups"]<max(PLAN["mbr_output_sizes"]):
            facts[dec]["gate"]="BLOCKED_INSUFFICIENT_POOL"
            continue
        np.save(HERE/"data"/f"{dec}_similarity.npy",sim,allow_pickle=False)
        ids=range(n)
        uniform=np.full(n,1/n)
        logp=np.array([r["model_log_probability"] for r in valid])
        w=softmax(logp/PLAN["mbr_probability_temperature"])
        facts[dec]["weighted_ess"]=float(1/(w@w))
        expected=mbr_expected(sim,uniform)
        ss=PLAN["mbr_quality_similarity_weight"]
        base=np.array([1-0.15*math.log1p(r["lattice_condition"])+(0.1 if r["relax_converged"] else 0.) for r in valid])
        atom_gate=p0["pass_gate"] and second["pass_gate"] and all(r["proxy_formation"] is not None and
                    r.get("independent_formation") is not None for r in valid)
        value=(np.array([-abs(r["proxy_formation"]-CENTER)/PLAN["mbr_property_temperature_ev"] for r in valid])
               if atom_gate else base)
        q80=p0["calibrators"]["P0"]["q80"]
        u=np.array([q80[category(r["proxy_formation"])] for r in valid]) if atom_gate else np.zeros(n)
        for i,r in enumerate(valid):
            r["proxy_uncertainty_radius_80"]=float(u[i]) if atom_gate else None
            r["model_probability_pool_weight"]=float(w[i])
        facts[dec]["gate"]="PROPERTY_EXPLORATORY" if atom_gate else "STRUCTURE_ONLY"
        order=sorted(ids,key=lambda i:(-float(value[i]),i))
        lp=sorted(ids,key=lambda i:(-float(logp[i]),i))
        for k in PLAN["mbr_output_sizes"]:
            methods={}
            def record(name,fn):
                tt=time.monotonic()
                selected=fn()
                dt=time.monotonic()-tt
                assert len(selected)==k and len(set(selected))==k and all(i in ids for i in selected)
                methods[name]=dict(**evaluate_set(selected,valid,sim),wall_s=dt)
            rng=np.random.default_rng(PLAN["seed"]+k)
            record("M0_random_valid",lambda:rng.permutation(n)[:k].tolist())
            record("M1_model_logp",lambda:lp[:k])
            if atom_gate:
                record("M2_property_rank",lambda:order[:k])
            record("M3_best_of_N_unique",lambda:dedup_ranking(order,valid,k))
            def diverse():
                chosen=[order[0]]
                while len(chosen)<k:
                    chosen.append(max((i for i in ids if i not in chosen),key=lambda i:
                                  (min(1-sim[i,j] for j in chosen),float(value[i]),-i)))
                return chosen
            record("M4_greedy_diversity",diverse)
            lam=PLAN["mbr_structure_diversity_penalty"]
            # Unweighted DMBR equation (9), with a separately documented materials quality term.
            q=value+ss*expected
            record("M5_DMBR_material",lambda:dmbr_improve(dmbr_greedy(ids,q,sim,k,lam),ids,q,sim,lam))
            record("M5_ref_pure_DMBR",lambda:dmbr_improve(dmbr_greedy(ids,expected,sim,k,lam),ids,expected,sim,lam))
            record("M6_KMBR_material",lambda:medoids(sim,uniform,ids,k))
            if atom_gate:
                tail=value-PLAN["mbr_uncertainty_weight"]*u/PLAN["mbr_property_temperature_ev"]-ss*(sim@w)
                record("M7_uncertain_weighted_DMBR",lambda:dmbr_improve(dmbr_greedy(ids,tail,sim,k,lam),ids,tail,sim,lam))
            for key,selected in methods.items():
                ledger.append(dict(decoder=dec,K_pool=64,k=k,method=key,scope=facts[dec]["gate"],**selected))
    if ledger:
        csv_out(HERE/"data/mbr_sets.csv",ledger)
    dump(HERE/"data/mbr_pool_enriched.json",pool)
    dump(HERE/"data/mbr_summary.json",dict(cohorts=facts,second_proxy_pass=second["pass_gate"],
        all_candidate_source_sha=digest(source),results=len(ledger),wall_s=time.monotonic()-started,
        production_claim="offline same-pool pilot, single frozen checkpoint"))
    print("P28 MBR",facts,"sets",len(ledger),flush=True)


if __name__=="__main__":
    main()
