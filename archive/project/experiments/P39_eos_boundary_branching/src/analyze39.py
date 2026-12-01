"""P39 fixed-candidate, paired geometry and equal-compute analysis."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
from pathlib import Path
import time

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
from scipy.stats import norm

from core39 import *
from geometry38 import from_file,match,metric,profile
from stages38 import fdr

CUTOFF=.20
BOOT=10000


def quant(v):
    return np.quantile(v,[.025,.975]).tolist() if len(v) else None


def bootstraps(units,count,tag):
    rng=np.random.default_rng(seed_for("statistics",tag))
    strata=defaultdict(list)
    for i,r in enumerate(units):
        strata[r["checkpoint"]].append(i)
    out=np.zeros((count,len(units)),dtype=np.int16)
    for indices in strata.values():
        out[:,indices]=rng.multinomial(len(indices),np.full(len(indices),1/len(indices)),size=count)
    return out


def wt_mean(x,weights):
    a=np.asarray(x,dtype=float)
    mask=np.isfinite(a)
    denom=EMAIL_REDACTED(float)
    y=EMAIL_REDACTED_to_num(a)
    return y[denom>0]/denom[denom>0]


def paired_delta(a,b,weights):
    x=np.asarray(a,float)-np.asarray(b,float)
    drew=wt_mean(x,weights)
    n=int(np.isfinite(x).sum())
    out=dict(delta=float(np.nanmean(x)) if n else None,ci95=quant(drew),n=n)
    if n:
        aa=np.asarray(a,float)
        bb=np.asarray(b,float)
        valid=np.isfinite(x)
        baseline=float(bb[valid].mean())
        out["relative"]=out["delta"]/baseline if baseline else None
        out["left"]=float(aa[valid].mean())
        out["right"]=baseline
        draw_base=wt_mean(np.where(valid,bb,np.nan),weights)
        positive=draw_base>0
        out["relative_ci95"]=quant(drew[positive]/draw_base[positive])
        out["p"]=float(min(1,2*min((np.sum(drew>=0)+1)/(len(drew)+1),(np.sum(drew<=0)+1)/(len(drew)+1))))
    return out


def stats_pair(f,u,a,b,weights):
    return paired_delta([x[f][a] for x in u],[x[f][b] for x in u],weights)


def get_structure(row):
    return from_file(row)


def fingerprint_geometry(row):
    s=get_structure(row)
    return row["sample_id"],profile(s)


def class_profiles(records,tag):
    start=time.monotonic()
    good=[r for r in records if r["reasonable"]]
    with ProcessPoolExecutor(max_workers=8) as pool:
        raw=dict(pool.map(fingerprint_geometry,good,chunksize=6))
    elapsed=time.monotonic()-start
    train=defaultdict(list)
    comps={r["composition"] for r in good}
    with (P26/"reports/P26_dataset_A_manifest.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            if r["Split"]=="train" and r["Composition"] in comps:
                train[r["Composition"]].append(Structure.from_str(r["CIF"],fmt="cif"))
    matcher=StructureMatcher(ltol=.2,stol=.3,angle_tol=5)
    known=defaultdict(list)
    classes={}
    per_match=defaultdict(float)
    fingerprints={}
    novel={}
    next_id=0
    for r in records:
        r["structure_class"]=None
        r["novel"]=None
        r["element_count"]=None
        r["nearest_train"]=None
        r["nearest_historical"]=None
        r["historical_structure_matched"]=None
        if not r["reasonable"]:
            continue
        t=time.monotonic()
        sid=r["sample_id"]
        s=get_structure(r)
        comp=r["composition"]
        fit=next((i for i,obj in known[comp] if match(matcher,s,obj)),None)
        if fit is None:
            fit=next_id
            next_id+=1
            novel[fit]=not any(match(matcher,s,k) for k in train[comp])
            known[comp].append((fit,s))
            classes[fit]=s
        # Cross-arm class identity and sample-specific novelty checks.
        r["structure_class"]=fit
        r["novel"]=not any(match(matcher,s,k) for k in train[comp]) if s is not classes[fit] else novel[fit]
        r["element_count"]=len(s.composition.elements)
        per_match[r["arm"],r["block"]]+=time.monotonic()-t
    m=DATA/"geometry_cache"
    m.mkdir(exist_ok=True)
    ids=list(raw)
    rdf,el,vol,ang=map(np.asarray,zip(*(raw[k] for k in ids),strict=True))
    np.savez(m/f"{tag}_fingerprints.npz",sample_id=ids,rdf=rdf,element=el,volume=vol,angle=ang)
    return dict(fingerprints=raw,per_match=per_match,fp_elapsed=elapsed)


def external_pool(filename):
    with np.load(filename,allow_pickle=False) as data:
        return list(zip(*(data[key] for key in ("rdf","element","volume","angle")),strict=True))


def arm_pool(rr,fp,train_fp):
    by_class={}
    for r in rr:
        if r["reasonable"]:
            by_class.setdefault(r["structure_class"],r["sample_id"])
    keep=list(by_class.values())
    arr=[fp[k] for k in keep]
    dm,am=metric(arr)
    other,_=metric(arr,train_fp)
    return by_class,dm,am,other


def pm_mean(m):
    if len(m)<2:
        return None
    data=m[np.triu_indices(len(m),1)]
    return float(np.nanmean(data)) if np.isfinite(data).any() else None


def list_summary(rr,arm,fp,train_fp):
    by_class,d,a,dt=arm_pool(rr,fp,train_fp)
    n=len(by_class)
    picked=set(by_class.values())
    endpoints=[r for r in rr if r["reasonable"]]
    accepted=[r for r in rr if r["sample_id"] in picked]
    k=d.copy()
    np.fill_diagonal(k,0.)
    condensed=squareform(k,checks=False)
    clusters=len(np.unique(fcluster(linkage(condensed,method="complete"),CUTOFF,criterion="distance"))) if n>1 else n
    np.fill_diagonal(d,np.inf)
    prop_cases=[r for r in rr if "formation_energy_per_atom" in r["condition"]]
    errs=[abs(r["eform_proxy"]-r["condition"]["formation_energy_per_atom"]) for r in endpoints
          if "formation_energy_per_atom" in r["condition"] and r.get("eform_proxy") is not None]
    hits=sum(x<=.35 for x in errs)
    return dict(arm=arm,requests=len(rr),reasonable=len(endpoints),unique=n,novel=sum(r["novel"] for r in accepted),
        syntax=sum(r["syntax_valid"] for r in rr),parsed=sum(r["parse_ok"] for r in rr),
        native_graph=sum(r["native_graph_ok"] for r in rr),reconstructed=sum(r["full_reconstruction"] for r in rr),
        geo=pm_mean(d),angle=pm_mean(a),nearest=float(d.min(-1).mean()) if n>1 else None,
        clusters=clusters,train_geometric_coverage=float((dt.min(axis=0)<=CUTOFF).mean()),
        mean_nearest_train=float(np.mean([r["nearest_train"] for r in accepted])),
        mean_nearest_historical=float(np.mean([r["nearest_historical"] for r in accepted])),
        all_reasonable_train_matched=sum(not r["novel"] for r in endpoints),
        targets_fe=len(prop_cases),reasonable_targets_fe=sum(r["reasonable"] for r in prop_cases),
        evaluated_proxy=len(errs),proxy_hits=hits,proxy_mae=float(np.mean(errs)) if errs else None,
        lengths=float(np.mean([r["generated_positions"] for r in rr])),
        failures=Counter(r["status"] for r in rr),compositions=len({r["composition"] for r in endpoints}))


def pair_table(records,units,fingerprints):
    by=defaultdict(dict)
    for r in records:
        by[r["unit_id"]][r["arm"],r["replicate"]]=r
    out=[]
    for unit in units:
        uid=unit["unit_id"]
        pos=len(unit["ids"])
        native_stop=sum(by[uid]["B1",i]["token_ids"][pos]==EOS for i in (0,1))
        vals={k:{} for k in ("distance","angle","joint","reasonable","unique_in_pair","novel_in_pair","distance_zero","matched")}
        for arm in ARMS:
            r,s=by[uid][arm,0],by[uid][arm,1]
            both=r["reasonable"] and s["reasonable"]
            vals["joint"][arm]=int(both)
            vals["reasonable"][arm]=.5*(int(r["reasonable"])+int(s["reasonable"]))
            vals["unique_in_pair"][arm]=len({x["structure_class"] for x in (r,s) if x["reasonable"]})
            vals["novel_in_pair"][arm]=len({x["structure_class"] for x in (r,s) if x["reasonable"] and x["novel"]})
            a=b=equal=None
            if both:
                d,g=metric([fingerprints[r["sample_id"]]],[fingerprints[s["sample_id"]]])
                a=float(d[0,0])
                b=float(g[0,0]) if np.isfinite(g[0,0]) else None
                equal=r["structure_class"]==s["structure_class"]
            vals["distance"][arm]=a
            vals["angle"][arm]=b
            vals["matched"][arm]=equal
            vals["distance_zero"][arm]=a or 0.
        out.append(dict(unit_id=uid,task=unit["task"],train_seed=unit["train_seed"],checkpoint=unit["checkpoint"],
                p_eos=unit["p_eos"],symmetry=unit["target_system"],length=len(unit["ids"]),n=unit["state"]["n"],
                edge_count=unit["state"]["edge_count"],components=unit["state"]["components"],B1_stop_count=native_stop,
                **vals))
    return out


def arm_structure_bootstrap(records,units,weights,fp):
    unit_index={x["unit_id"]:i for i,x in enumerate(units)}
    values={}
    for arm in ARMS:
        valid=[r for r in records if r["arm"]==arm and r["reasonable"]]
        selected={}
        for r in valid:
            selected.setdefault(r["structure_class"],r)
        k=list(selected)
        pos={v:i for i,v in enumerate(k)}
        hits=np.zeros((len(k),len(units)),dtype=np.int16)
        for r in valid:
            hits[pos[r["structure_class"]],unit_index[r["unit_id"]]]=1
        novelty=np.asarray([r["novel"] for r in selected.values()],float)
        d,a=metric([fp[r["sample_id"]] for r in selected.values()])
        entries={x:[] for x in ("geo","angle","unique","novel")}
        for i in range(0,len(weights),250):
            present=(weights[i:i+250]@hits.T>0).astype(float)
            u=present.sum(1)
            entries["unique"].extend(u)
            entries["novel"].extend(present@novelty)
            for key,dd in (("geo",d),("angle",a)):
                valid_pairs=np.isfinite(dd)
                np.fill_diagonal(valid_pairs,False)
                num=np.where(valid_pairs,dd,0.)
                denom=np.einsum("bi,ij,bj->b",present,valid_pairs.astype(float),present,optimize=True)
                a1=np.einsum("bi,ij,bj->b",present,num,present,optimize=True)
                entries[key].extend(np.divide(a1,denom,out=np.full(len(present),np.nan),where=denom>0))
        values[arm]={n:np.asarray(v) for n,v in entries.items()}
    return values


def fixed_count_contributions(byarm,units):
    """Assign each observed distinct structure to its first valid request in each arm."""
    indices={row["unit_id"]:i for i,row in enumerate(units)}
    values={}
    for arm,records in byarm.items():
        unique=np.zeros(len(units))
        novel=np.zeros(len(units))
        seen=set()
        for row in records:
            key=row["structure_class"]
            if row["reasonable"] and key not in seen:
                i=indices[row["unit_id"]]
                unique[i]+=1
                novel[i]+=int(row["novel"])
                seen.add(key)
        values[arm]={"unique":unique,"novel":novel}
    return values


def equal_size_pools(byarm,fp,train):
    pools={a:arm_pool(r,fp,train) for a,r in byarm.items()}
    flat={}; fields={}
    rng=np.random.default_rng(seed_for("equal_n_unique"))
    n=min(len(v[0]) for v in pools.values())
    if n<2:
        return {}
    for arm,(_,d,a,t) in pools.items():
        geom=[]; angle=[]; cover=[]
        for i in range(2000):
            ix=rng.choice(len(d),n,replace=False)
            geom.append(pm_mean(d[np.ix_(ix,ix)]))
            angle.append(pm_mean(a[np.ix_(ix,ix)]))
            cover.append(float((t[ix].min(axis=0)<=CUTOFF).mean()))
        flat[arm]={"geo":np.array(geom),"angle":np.array(angle),"coverage":np.array(cover)}
        fields[arm]={k:dict(mean=float(v.mean()),interval=quant(v)) for k,v in flat[arm].items()}
    fields["n_equal"]=n
    fields["B2_minus_B1"]={k:dict(mean=float((flat["B2"][k]-flat["B1"][k]).mean()),
                interval=quant(flat["B2"][k]-flat["B1"][k])) for k in flat["B2"]}
    return fields


def cost_table(gpu,cpu,parents,profiles,byarm,fp,train):
    time_p=sum(r["seconds"] for r in parents["cost"])
    base=dict(wall_s=time_p,gpu_s=time_p,forwards=sum(r["forwards"] for r in parents["cost"]),
              generated_tokens=sum(r["generated_tokens"] for r in parents["cost"]),
              row_tokens=sum(r["row_tokens"] for r in parents["cost"]),
              parser_cpu_s=sum(r["parser_s"] for r in parents["cost"]))
    structured={(r["arm"],r["block"]):r for r in cpu["batches"]}
    lines=defaultdict(list)
    for v in gpu["batches"]:
        w=structured[v["arm"],v["block"]]
        match_s=profiles["per_match"][v["arm"],v["block"]]
        lines[v["arm"]].append(dict(v,gpu_s=v["seconds"],wall_s=v["seconds"]+w["cpu_wall_s"]+match_s,
             match_s=match_s,parser_cpu_s=v["parser_s"]+w["pdf_parse_s"],
             cif_cpu_service_s=w["reconstruct_service_s"],cpu_wall_s=w["cpu_wall_s"],worker_cpu_s=w["cpu_s"]))
    bills={}
    short={}
    paired_budget={}
    cost_keys=("gpu_s","generated_tokens","forwards","row_tokens","wall_s")
    for accounting in ("fully_charged","given_prefix"):
        totals={}
        for arm in ARMS:
            t={k:sum(r[k] for r in lines[arm]) for k in (*cost_keys,"match_s","parser_cpu_s","cif_cpu_service_s","cpu_wall_s","worker_cpu_s")}
            if accounting=="fully_charged" and arm in ("B1","B2"):
                for k,v in base.items():
                    t[k]+=v
            classes={v["structure_class"] for v in byarm[arm] if v["reasonable"]}
            t["unique_per_wall_min"]=60*len(classes)/t["wall_s"]
            totals[arm]=t
        bills[accounting]=totals
        short[accounting]={}
        paired_budget[accounting]={}

        def matched_cap(budget,arms):
            cap=min(totals[arm][budget] for arm in arms)
            rec={}
            for arm in arms:
                initial=base[budget] if accounting=="fully_charged" and arm in ("B1","B2") else 0
                running=initial
                kept=set()
                for row in lines[arm]:
                    if running+row[budget]>cap+1e-9:
                        break
                    running+=row[budget]
                    kept.add(row["block"])
                candidates=[v for v in byarm[arm] if v["block"] in kept]
                valid=[v for v in candidates if v["reasonable"]]
                classes={r["structure_class"] for r in valid}
                novelty={r["structure_class"] for r in valid if r["novel"]}
                rec[arm]=dict(batches=len(kept),requests=len(candidates),reasonable=len(valid),unique=len(classes),
                              novel=len(novelty),cost=running,discovery_cost=initial,unspent=max(0.,cap-running))
            return dict(cap=cap,arms=rec)

        for budget in cost_keys:
            short[accounting][budget]=matched_cap(budget,ARMS)
            paired_budget[accounting][budget]=matched_cap(budget,("B1","B2"))
    return dict(billing=bills,equal_budget=short,equal_budget_B1_B2=paired_budget,discovery=base,
                matching_seconds=profiles["fp_elapsed"],batches=lines)


def split_facts(u):
    return {"task":u["task"],"checkpoint":u["checkpoint"],"train_seed":str(u["train_seed"]),
            "eos":str(int(np.searchsorted([.2,.5],u["p_eos"],side="right"))),
            "length":str(u["length"]//100),"nodes":str(int(np.searchsorted([9,15],u["n"],side="right"))),
            "edges":str(int(np.searchsorted([21,51],u["edge_count"],side="right"))),
            "components":str(min(u["components"],3)),"crystal_system":u["symmetry"]}


def main(stage):
    root=RUN/stage
    units=read(root/"prefix_manifest.json")
    gpu=read(root/"generation_receipt.json")
    cpu=read(root/"evaluation_receipt.json")
    parents=read(root/"parent_discovery_receipt.json")
    assert gpu["prefix_manifest_sha"]==digest(root/"prefix_manifest.json") and len({r["parent_request_id"] for r in units})==len(units)
    records=[]
    for a in cpu["batches"]:
        records+=read(HERE/a["outputs"])
    records.sort(key=lambda r:(r["candidate_id"],r["arm"]))
    assert len(records)==len({r["sample_id"] for r in records})==len(units)*8
    profiling=class_profiles(records,stage)
    fp=profiling["fingerprints"]
    training=external_pool(OLD/"data/geometry_train.npz")
    hist=[f for a in ("C0","C2") for f in external_pool(OLD/"data"/f"historical_fingerprints_{a}.npz")]
    good=[r for r in records if r["reasonable"]]
    x=[fp[r["sample_id"]] for r in good]
    gt,_=metric(x,training)
    gh,_=metric(x,hist)
    for j,r in enumerate(good):
        r["nearest_train"]=float(gt[j].min())
        r["nearest_historical"]=float(gh[j].min())
    byarm={a:[v for v in records if v["arm"]==a] for a in ARMS}
    summaries={a:list_summary(r,a,fp,training) for a,r in byarm.items()}
    pairs=pair_table(records,units,fp)
    w=bootstraps(units,BOOT,stage)
    pooled_draws=arm_structure_bootstrap(records,units,w,fp)
    fixed_counts=fixed_count_contributions(byarm,units)
    paired={}
    for a in ("B1","B3","B0"):
        pair={f:stats_pair(f,pairs,"B2",a,w) for f in
              ("distance","distance_zero","angle","joint","reasonable","unique_in_pair","novel_in_pair")}
        pair["global"]={k:dict(delta=summaries["B2"][k]-summaries[a][k],
                   ci95=quant((pooled_draws["B2"][k]-pooled_draws[a][k])[np.isfinite(pooled_draws["B2"][k]-pooled_draws[a][k])]),
                   relative=(summaries["B2"][k]-summaries[a][k])/summaries[a][k] if summaries[a][k] else None)
                   for k in ("geo","angle")}
        for key in ("unique","novel"):
            left=fixed_counts["B2"][key]
            right=fixed_counts[a][key]
            stat=paired_delta(left,right,w)
            point=summaries["B2"][key]-summaries[a][key]
            assert abs(stat["delta"]*len(units)-point)<1e-9
            pair["global"][key]=dict(delta=point,ci95=[float(x*len(units)) for x in stat["ci95"]],
                relative=stat["relative"],relative_ci95=stat["relative_ci95"],
                ci_scope="fixed first-representative per-parent contributions",
                resampled_occupancy_difference_range=quant(pooled_draws["B2"][key]-pooled_draws[a][key]))
        paired[a]=pair
    equal=equal_size_pools(byarm,fp,training)
    totals=cost_table(gpu,cpu,parents,profiling,byarm,fp,training)
    by_stratum=defaultdict(list)
    for j,u in enumerate(pairs):
        for k,v in split_facts(u).items():
            by_stratum[k,v].append(j)
    strata=[]
    for (k,v),indices in sorted(by_stratum.items()):
        sel=[pairs[j] for j in indices]
        sub=[units[j] for j in indices]
        draws=bootstraps(sub,2000,f"{k}:{v}")
        strata.append(dict(stratum=k,value=v,n=len(indices),
                      **{f:stats_pair(f,sel,"B2","B1",draws) for f in ("distance","reasonable","unique_in_pair")}))
    eligible=[r for r in strata if r["stratum"]=="eos" and r["distance"].get("p") is not None]
    if eligible:
        for row,q in zip(eligible,fdr([r["distance"]["p"] for r in eligible]),strict=True):
            row["distance_q"]=float(q)
    all_classes={a:{r["structure_class"] for r in byarm[a] if r["reasonable"]} for a in ARMS}
    relative={}
    for a in ("B0","B1","B3"):
        relative[a]=dict(new_B2=len(all_classes["B2"]-all_classes[a]),
                         lost_B2=len(all_classes[a]-all_classes["B2"]),shared=len(all_classes[a]&all_classes["B2"]))
    useful={a:dict(branch0=sum(r["reasonable"] for r in byarm[a] if r["replicate"]==0),
                   branch1=sum(r["reasonable"] for r in byarm[a] if r["replicate"]==1),
                   joint=sum(r["joint"][a] for r in pairs),within_pair_same=sum(r["matched"][a] is True for r in pairs))
            for a in ARMS}
    relevant=paired["B1"]
    throughput=totals["billing"]["fully_charged"]
    checks=dict(distance=relevant["distance"]["ci95"] is not None and relevant["distance"]["ci95"][0]>0,
                noninferiority=relevant["reasonable"]["ci95"][0]>=-.05,
                unique=relevant["global"]["unique"]["delta"]>0,
                whole_geometry=equal["B2_minus_B1"]["geo"]["mean"]>0 and relevant["global"]["geo"]["ci95"][0]>0,
                throughput=throughput["B2"]["unique_per_wall_min"]>=.9*throughput["B1"]["unique_per_wall_min"])
    outcome="GO" if all(checks.values()) else "STOP"
    sd=np.array([float(r["distance"]["B2"])-float(r["distance"]["B1"]) for r in pairs if
       r["distance"]["B2"] is not None and r["distance"]["B1"] is not None],dtype=float)
    fraction=len(sd)/len(pairs)
    reasonable=np.array([r["reasonable"]["B2"]-r["reasonable"]["B1"] for r in pairs])
    factor=norm.ppf(.975)+norm.ppf(.80)
    sensitivity={str(n):dict(geo_pointwise_mde=float(factor*sd.std(ddof=1)/np.sqrt(n*fraction)),
                            reasonable_pointwise_mde=float(factor*reasonable.std(ddof=1)/np.sqrt(n))) for n in (128,300,500,1000)}
    stop_patterns={}
    for k in (0,1,2):
        subset=[r for r in pairs if r["B1_stop_count"]==k]
        valid=[r["distance"]["B2"]-r["distance"]["B1"] for r in subset if all(
            r["distance"][a] is not None for a in ("B1","B2"))]
        stop_patterns[str(k)]=dict(
            observed=len(subset),complete_pairs=len(valid),mean_distance_delta=float(np.mean(valid)) if valid else None,
            expected=float(sum({0:(1-r["p_eos"])**2,1:2*r["p_eos"]*(1-r["p_eos"]),2:r["p_eos"]**2}[k] for r in pairs)))
    output=dict(stage=stage,summary=summaries,paired=paired,equal_size=equal,relative_classes=relative,arms_branch=useful,
       strata=strata,cost=totals,checks=checks,decision=outcome,unit_count=len(units),candidate_count=len(records),
       one_training_seed=units[0]["train_seed"],power_sensitivity=sensitivity,B1_stop_patterns=stop_patterns,
       complete_four_arm_pairs=len(sd))
    dump(DATA/f"{stage}_analysis.json",output)
    if stage=="pilot_v1_s42":
        dump(DATA/"decision_pilot.json",dict(decision=outcome,gates=checks,units=len(units),requests=len(records)))
    dump(DATA/f"{stage}_paired_prefix.json",pairs)
    for r in records:
        r.pop("traceback",None)
    keys=("sample_id","arm","branch","task","train_seed","unit_id","prefix_id","block","checkpoint","target_system",
          "syntax_valid","parse_ok","full_reconstruction","reasonable","status","error","first_eos","eform_proxy",
          "structure_class","novel","nearest_train","nearest_historical","generated_positions","evidence_dir","structure_json",
          "sampling_rng_seed","reconstruction_seed")
    csv_out(DATA/f"{stage}_per_endpoint.csv",[{k:r.get(k) for k in keys} for r in records])
    print("P39",outcome,checks,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",nargs="?",default="pilot_v1_s42")
    main(ap.parse_args().stage)
