"""Fixed-pool exact k-DPP and six matched controls with an independent geometry assay."""
import hashlib
from collections import defaultdict, Counter
from itertools import combinations
from pathlib import Path
import math
import os
import time
import tracemalloc

import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.special import eval_legendre, logsumexp, softmax
from scipy.spatial.distance import pdist, squareform
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure

from io31 import DATA,D,HERE,P26,ROOT,read,rows,csv_out,dump,endpoint,seed
from mbr28 import fingerprint, mbr_expected, dmbr_greedy, dmbr_improve, medoids

METHODS=("D0","D1","D2","D3","D4","D5","D6_Q0","D6_Q1")
METRICS=("fingerprint_mean","fingerprint_min","fingerprint_nn","independent_mean","independent_min",
         "independent_nn","independent_cover_distance","clusters","elements_jaccard","space_group_count",
         "novel","reasonable","unique","mean_logp","best_logp","best_geometry","geometry_quality",
         "eform_pred_n","eform_error","eform_hit","selection_s")


def mean_frame(s):
    s=s.get_primitive_structure(tolerance=.25).get_reduced_structure()
    neighborhoods=s.get_all_neighbors(9)
    val=[]
    for i,neighbors in enumerate(neighborhoods):
        near=sorted(neighbors,key=lambda r:r.nn_distance)[:8]
        if len(near)<4:
            near=sorted(s.get_neighbors(s[i],15),key=lambda r:r.nn_distance)[:8]
        if len(near)<4:
            raise ValueError("Insufficient periodic neighbors")
        xyz=np.array([r.coords for r in near])-s[i].coords
        length=np.linalg.norm(xyz,axis=-1)
        unit=xyz/length[:,None]
        ang=np.clip(unit@unit.T,-1,1)
        harm=[math.sqrt(max(0.,eval_legendre(l,ang).mean())) for l in (4,6,8)]
        val.append([*harm,float(length[0]/length[-1])])
    val=np.array(val)
    return np.concatenate([val.mean(axis=0),val.std(axis=0),np.median(val,axis=0)])


def geometry():
    tick=time.monotonic()
    archive=read(DATA/"p30_request_index.json")
    score_bank={q["sample_id"]:q for by in read(DATA/"scores.json")["models"] for q in by["results"]}
    train=defaultdict(list)
    tags={r["composition"] for r in archive if r["arm"] in ("C0","C2") and r["reasonable"]}
    for row in rows(P26/"reports/P26_dataset_A_manifest.csv"):
        if row["Split"]=="train" and row["Composition"] in tags:
            train[row["Composition"]].append(Structure.from_str(row["CIF"],fmt="cif"))
    matcher=StructureMatcher(ltol=.2,stol=.3,angle_tol=5)
    pools=defaultdict(list)
    objects={}
    for r in archive:
        if r["arm"] not in ("C0","C2"):
            continue
        pools[r["cohort"],r["arm"],r["model_path"],r["condition_key"]].append(r)
        if r["reasonable"]:
            assert r["readout_status"]=="OK" and r["weight_sha"]
            obj=Structure.from_dict(read(endpoint(r)))
            if r["arm"]=="C2":
                assert score_bank[r["sample_id"]]["weight_sha"]==r["weight_sha"]
            match=train[r["composition"]]
            novel=not any(matcher.fit(obj,t) and matcher.fit(t,obj) for t in match)
            f,e,v=fingerprint(obj)
            sg=int(obj.get_space_group_info(symprec=.1)[1])
            records=dict(sample_id=r["sample_id"],rdf=f.tolist(),composition_feature=e.tolist(),
                         primitive_volume_per_atom=v,independent=mean_frame(obj).tolist(),
                         train_novel=novel,sg=sg,mean_logp=score_bank.get(r["sample_id"],{}).get("mean_logp"))
            objects[r["sample_id"]]=(obj,records)
    by_key={}
    pool_meta=[]
    for tag,rr in sorted(pools.items()):
        mixes={(r["weight_sha"],r["condition_key"]) for r in rr}
        assert len(mixes)==1
        eligible=[]
        grouped=defaultdict(list)
        duplicate=[]
        for r in sorted(rr,key=lambda r:(r["candidate_id"],r["sample_id"])):
            if not r["reasonable"]:
                continue
            obj,feat=objects[r["sample_id"]]
            matches=[key for key,other in grouped[r["composition"]]
                     if matcher.fit(obj,other) and matcher.fit(other,obj)]
            if matches:
                duplicate.append(dict(sample_id=r["sample_id"],representative=matches[0]))
                continue
            grouped[r["composition"]].append((r["sample_id"],obj))
            value=1-.15*math.log1p(r["lattice_condition"])+(.1 if r["relax_converged"] else 0.)
            eligible.append(dict(**feat,geometry_quality=value,relax_converged=r["relax_converged"],
                                 target=r["condition"].get("formation_energy_per_atom"),
                                 eform_proxy=r.get("eform_proxy"),elements=r["elements"],
                                 request_id=r["candidate_id"]))
        by_key[tag]=eligible
        pool_meta.append(dict(pool_sha=tag_id(tag),cohort=tag[0],decoder=tag[1],model=tag[2],
            condition=tag[3],seed=rr[0]["train_seed"],weight_sha=rr[0]["weight_sha"],
            requests=len(rr),reasonable=sum(r["reasonable"] for r in rr),eligible=len(eligible),
            failed=dict(Counter(r["status"] for r in rr if not r["reasonable"])),duplicates=duplicate,
            selected_possible={str(k):len(eligible)>=k for k in D["top_k"]},
            candidate_ids=[r["sample_id"] for r in eligible],raw_ids=[r["sample_id"] for r in rr]))
    dump(DATA/"pool_manifest.json",pool_meta)
    csv_out(DATA/"structural_features.csv",[dict(k[1]) for k in objects.values()])
    return by_key,pool_meta,time.monotonic()-tick


def tag_id(tag):
    return f"{seed(*tag):016x}"


def features(p):
    rdf=np.array([x["rdf"] for x in p])
    elem=np.array([x["composition_feature"] for x in p])
    lv=np.log([x["primitive_volume_per_atom"] for x in p])
    s=.75*(rdf@rdf.T)+.15*(elem@elem.T)+.10*np.exp(-abs(lv[:,None]-lv))
    s=(s+s.T)/2
    # Squared Hilbert chordal distance of the proved-PSD composite Gram.
    d2=np.maximum(np.diag(s)[:,None]+np.diag(s)[None,:]-2*s,0)
    metric=1-np.clip(s,0,1)
    np.fill_diagonal(metric,0.)
    good=np.sqrt(d2[np.triu_indices(len(p),1)])
    band=float(np.median(good[good>1e-12])) if np.any(good>1e-12) else 1.
    k=np.exp(-d2/(2*band**2))
    alternate=np.exp(-metric**2/(2*band**2))
    independent=squareform(pdist(np.array([x["independent"] for x in p])))/math.sqrt(12)
    elem_j=np.zeros_like(s)
    for i,j in combinations(range(len(p)),2):
        a,b=set(p[i]["elements"]),set(p[j]["elements"])
        elem_j[i,j]=elem_j[j,i]=1-len(a&b)/len(a|b)
    ids=(fcluster(linkage(squareform(independent),method="average"),
                  D["cluster_cut_distance"],criterion="distance") if len(p)>1 else np.ones(1,dtype=int))
    raw_eig=np.linalg.eigvalsh(alternate)
    eig=np.linalg.eigvalsh(k)
    eps=1e-10
    assert np.max(np.abs(k-k.T))<eps and eig.min()>-eps
    return (metric,k,independent,elem_j,ids),dict(n=len(p),bandwidth=band,
             raw_rbf_min_eig=float(raw_eig.min()),kernel_min_eig=float(eig.min()),
             gram_min_eig=float(np.linalg.eigvalsh(s).min()))


def k_subsets(n,k):
    return np.array(list(combinations(range(n),k)),dtype=int).reshape((-1,k))


def law(kernel,sets,log_quality):
    sign,ld=np.linalg.slogdet(kernel[sets[:,:,None],sets[:,None,:]])
    if np.any(sign < 0):
        raise ValueError("Indefinite principal minor")
    weight=np.where(sign>0,ld+2*log_quality[sets].sum(axis=1),-np.inf)
    if not np.isfinite(weight).any():
        raise ValueError("Zero determinant for every complete set")
    logprob=weight-logsumexp(weight)
    return np.exp(logprob)


def greedy(dist,quality,k):
    chosen=[int(np.argmax(quality))]
    for _ in range(1,k):
        next_id=max((i for i in range(len(quality)) if i not in chosen),
                    key=lambda i:(min(dist[i,j] for j in chosen),quality[i],-i))
        chosen.append(next_id)
    return chosen


def values(p,mat,sub):
    r=[p[i] for i in sub]
    fp,k,heldout,cm,clusters=mat
    n=len(p)
    pairs=np.triu_indices(len(sub),1)
    def distances(m,lk):
        if len(sub)==1:
            return {f"{lk}_{key}":None for key in ("mean","min","nn")}
        ss=m[np.ix_(sub,sub)]
        e=ss[pairs]
        diag=np.where(np.eye(len(sub)),np.inf,ss)
        return {f"{lk}_mean":float(e.mean()),f"{lk}_min":float(e.min()),f"{lk}_nn":float(diag.min(1).mean())}
    err=[abs(x["eform_proxy"]-x["target"]) for x in r if x["target"] is not None and x["eform_proxy"] is not None]
    return dict(**distances(fp,"fingerprint"),**distances(heldout,"independent"),
         independent_cover_distance=float(heldout[sub].min(0).mean()),clusters=len(set(clusters[sub])),
         elements_jaccard=float(cm[np.ix_(sub,sub)][pairs].mean()) if len(sub)>1 else None,
         space_group_count=len({x["sg"] for x in r}),novel=sum(x["train_novel"] for x in r),
         reasonable=len(r),unique=len(r),mean_logp=float(np.mean([x["mean_logp"] for x in r])) if r[0]["mean_logp"] is not None else None,
         best_logp=max(x["mean_logp"] for x in r) if r[0]["mean_logp"] is not None else None,
         best_geometry=max(x["geometry_quality"] for x in r),
         geometry_quality=float(np.mean([x["geometry_quality"] for x in r])),
         eform_pred_n=len(err),eform_error=float(np.mean(err)) if err else None,
         eform_hit=sum(x<=.35 for x in err))


def summarized(rows):
    keys=tuple(rows[0])
    return {k:float(np.mean([r[k] for r in rows if r[k] is not None]))
            if any(r[k] is not None for r in rows) else None for k in keys}


def select(p,mat,k,pid):
    now=time.monotonic()
    fp,kernel,_,_,_=mat
    n=len(p)
    units=np.arange(n)
    quality=np.array([x["geometry_quality"] for x in p])
    logp=np.array([x["mean_logp"] for x in p])
    assert np.isfinite(logp).all()
    reps=D["dpp_reps"]
    from io28 import PLAN as P28_PLAN
    sim=1-fp
    weight=np.full(n,1./n)
    lam=P28_PLAN["mbr_structure_diversity_penalty"]
    semantic=quality+P28_PLAN["mbr_quality_similarity_weight"]*mbr_expected(sim,weight)
    sets={}
    meter={}
    def run(label,fn):
        start=time.perf_counter()
        sets[label]=np.asarray(fn(),dtype=int)
        meter[label]=time.perf_counter()-start
    rng=np.random.default_rng(seed(pid,k,"random"))
    run("D0",lambda:np.stack([rng.permutation(n)[:k] for _ in range(reps)]))
    run("D1",lambda:[np.lexsort((units,-logp))[:k]])
    run("D2",lambda:[np.lexsort((units,-logp,-quality))[:k]])
    run("D3",lambda:[greedy(fp,quality,k)])
    run("D4",lambda:[medoids(sim,weight,units,k)])
    run("D5",lambda:[dmbr_improve(dmbr_greedy(units,semantic,sim,k,lam),units,semantic,sim,lam)])
    start=time.perf_counter()
    opts=k_subsets(n,k)
    setup=time.perf_counter()-start
    for label,lw in (("D6_Q0",np.zeros(n)),("D6_Q1",.5*(logp-logp.max()))):
        rng=np.random.default_rng(seed(pid,k,label))
        run(label,lambda:opts[rng.choice(len(opts),size=reps,p=law(kernel,opts,lw))])
        meter[label]+=setup
    items={}
    selected={}
    for label,x in sets.items():
        assert x.shape[1]==k and all(len(set(part))==k for part in x)
        out=summarized([values(p,mat,part) for part in x])
        items[label]=dict(out,selection_s=meter[label])
        selected[label]=[[p[j]["sample_id"] for j in it] for it in x.tolist()]
    return items,selected


def paired(data,first,other,field):
    l={r["pool"]:r for r in data if r["method"]==first}
    r={v["pool"]:v for v in data if v["method"]==other}
    assert l.keys()==r.keys()
    if not l or next(iter(l.values()))[field] is None:
        return None
    rng=np.random.default_rng(seed("paired",field,first,other))
    units=defaultdict(list)
    for key,v in l.items():
        units[v["seed"]].append(float(v[field])-float(r[key][field]))
    blocks=[]
    count=0
    for v in units.values():
        blocks.append(rng.choice(v,(D["bootstrap_reps"],len(v))).sum(1))
        count+=len(v)
    boot=np.sum(blocks,axis=0)/count
    mu=sum(sum(v) for v in units.values())/count
    return dict(delta=mu,ci=np.quantile(boot,[.025,.975]).tolist(),n=count,
                cluster={str(s):float(np.mean(x)) for s,x in units.items()})


def circuit_test():
    k=np.array([[1,.9,0],[.9,1,.1],[0,.1,1.]])
    exact=k_subsets(3,2)
    p=law(k,exact,np.zeros(3))
    assert np.allclose(p,[.19,1,.99]/np.sum([.19,1,.99]),rtol=1e-12)
    lw=np.log([1.0,2.,.5])
    assert np.allclose(law(k,k_subsets(3,1),lw),np.array([1,4,.25])/5.25)
    assert k_subsets(3,3).shape==(1,3)


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    start=time.monotonic()
    circuit_test()
    pools,meta,geometry_time=geometry()
    table=[]
    kernels=[]
    sets=[]
    matched=[]
    tracemalloc.start()
    for tag,p in sorted(pools.items()):
        coh,arm,model,cond=tag
        if arm!="C2" or not p:
            continue
        start_kernel=time.perf_counter()
        mats,receipt=features(p)
        pid=tag_id(tag)
        kernels.append(dict(pool=pid,cohort=coh,seconds=time.perf_counter()-start_kernel,**receipt))
        seed_id=int(Path(model).parts[-3]) if coh=="P30-B" else int(Path(model).parts[-2].split("seed")[-1])
        for k in D["top_k"]:
            if k>len(p):
                continue
            out,manifest=select(p,mats,k,pid)
            for method,v in out.items():
                table.append(dict(pool=pid,cohort=coh,seed=seed_id,model=model,condition=cond,k=k,method=method,**v))
            sets.append(dict(pool=pid,k=k,methods=manifest))
        # Compare matching condition, model and set size across C0/C2.
        ctl=pools.get((coh,"C0",model,cond),[])
        k0=len(ctl)
        if 2<=k0<=len(p):
            cf,ci=features(ctl)
            left=values(ctl,cf,np.arange(k0))
            right,z=select(p,mats,k0,pid+"matched")
            matched.append(dict(pool=pid,cohort=coh,seed=seed_id,k=k0,C0=left,
                C2_full=values(p,mats,np.arange(len(p))),D6_Q0=right["D6_Q0"],D6_Q1=right["D6_Q1"],
                D3=right["D3"],D4=right["D4"],D6_selected=z["D6_Q0"]))
    peak=tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    csv_out(DATA/"dpp_per_pool.csv",table)
    csv_out(DATA/"kernel_audit.csv",kernels)
    dump(DATA/"selection_manifest.json",sets)
    dump(DATA/"matched_restoration.json",matched)
    pooled={}
    for coh in ("P30-A","P30-B"):
        for k in D["top_k"]:
            q=[r for r in table if r["cohort"]==coh and r["k"]==k]
            if not q:
                continue
            block={m:[r for r in q if r["method"]==m] for m in METHODS}
            cms={}
            for qid in ("D6_Q0","D6_Q1"):
                cms[qid]={cont:{d:paired(q,qid,cont,d) for d in ("independent_mean","fingerprint_mean",
                     "independent_cover_distance","novel","geometry_quality","mean_logp")}
                     for cont in D["required_strong_comparators"]}
            pooled[coh+f":{k}"]=dict(n=len(block["D0"]),means={m:summarized([{v:r[v] for v in METRICS} for r in h])
                       for m,h in block.items()},comparisons=cms)
    primary=pooled["P30-B:10"]
    status="STOP"
    controls=primary["comparisons"][D["dpp_primary"]]
    novelty=all(k["novel"]["delta"]>=-.25 for k in controls.values())
    benefit=all(k["independent_mean"]["ci"][0]>0 for k in controls.values())
    if benefit and novelty:
        status="CONDITIONAL GO"
    dump(DATA/"dpp_summary.json",dict(primary="P30-B:10",result=status,primary_support=len(controls),
        novelty_guard=novelty,independent_gate=benefit,exclusive_quality="reasonable unique setting for all selectors",
        kernel_python_peak_bytes=peak,cpu_wall_s=time.monotonic()-start,geometry_wall_s=geometry_time,
        candidate_count=sum(r["n"] for r in kernels),kernel_seconds=sum(r["seconds"] for r in kernels),
        pools=pooled))
    print("P31 DPP",status,len(kernels),len(matched),primary["n"],flush=True)

if __name__=="__main__":
    main()
