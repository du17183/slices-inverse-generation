"""Replayable per-edge bitsets and held-out neighborhood perturbation diagnostics."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import time
import traceback
import warnings

import numpy as np
from scipy.stats import rankdata

from geometry_common import detect

from econ_vectorized import FIXED, GRID, HOLD, REFERENCE, STRESS, check_native, readout, score_distances, wrap
from p19_common import OUT, gkeys, jdump, save, store
from periodic_relation import relation
from periodic_graph_validator import Graph, parse_text
from perturb_assets import aligned_graph,from_archive,load,structure

SCALES=(.001,.005,.01,.02,.05)
REPEATS=20
REFI=tuple(GRID.index(x) for x in REFERENCE)
HELDI=tuple(GRID.index(x) for x in HOLD)
STRESSI=tuple(GRID.index(x) for x in STRESS)
MODES={"fixed_coords":(FIXED,),"joint":HELDI,"joint_stress":STRESSI}


def bits_for(e,sets):
    return sum(1<<i for i,s in enumerate(sets) if e in s)


def perturb_seed(unit,scale_index,repeat):
    d=hashlib.sha256(unit.encode()).digest()[:16]
    ids=[int.from_bytes(d[i:i+4],"big") for i in range(0,16,4)]
    return [190557,*ids,scale_index,repeat]


def displacement(s,unit,sd,idx,rep,orbit=None):
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence(perturb_seed(unit,idx,rep))))
    cart=rng.normal(0.,sd,size=(len(s),3))
    x=EMAIL_REDACTED(s.lattice.matrix)
    if orbit:
        R=np.asarray(orbit["rotations"])
        perm=np.asarray(orbit["permutations"])
        x=np.einsum("sij,snj->sni",np.linalg.inv(R),x[perm]).mean(axis=0)
        std=float(np.sqrt(np.mean(np.square(EMAIL_REDACTED))))
        if std<1e-12:
            raise ValueError("no coordinate degrees of freedom in preserved orbit")
        x*=sd/std
        err=x[perm]-np.einsum("sij,nj->sni",R,x)
        if np.max(np.abs(err))>2e-7:
            raise ValueError("correlated orbit perturbation violates fixed operations")
    return x,float(np.sqrt(np.mean(np.square(EMAIL_REDACTED))))


def masks(indices,width=1):
    return sum(1<<(r*len(GRID)+j) for r in range(width) for j in indices)


def predict(y,probs,distance,normalized):
    n=len(y)
    if not n:
        return {}
    pred=probs>=.50
    p=int(np.sum(y))
    k=int(np.sum(pred))

    def binary(test):
        tp=int(np.sum(test&y))
        fp=int(np.sum(test&~y))
        fn=p-tp
        return dict(precision=tp/(tp+fp) if tp+fp else None, recall=tp/p if p else None,
                    f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None)
    top=np.zeros(n,dtype=bool)
    top[np.argsort(distance,kind="stable")[:k]]=True
    out=binary(pred)
    out.update({q+"_distance_topk":v for q,v in binary(top).items()})
    out.update(brier=float(np.mean(np.square(probs-y))),n_edges=n,n_positive=p,n_negative=n-p)
    bins=np.minimum((probs*10).astype(int),9)
    ece=0.
    for kbin in np.unique(bins):
        take=bins==kbin
        ece+=take.sum()/n*abs(probs[take].mean()-y[take].mean())
    out["ece_10"]=float(ece)
    if not p or p==n:
        return out

    def rank_metrics(score):
        r=rankdata(score)
        auc=(r[y].sum()-p*(p+1)/2)/(p*(n-p))
        order=np.argsort(-score,kind="stable")
        s=score[order]
        cuts=np.r_[np.flatnonzero(np.diff(s)),n-1]
        t=np.cumsum(y[order])[cuts]
        ap=np.sum(np.diff(np.r_[0,t])/p*(t/(cuts+1)))
        return float(auc),float(ap)

    for label,values in (("",probs),("_distance",-distance),("_relative",-normalized)):
        out["auroc"+label],out["auprc"+label]=rank_metrics(values)
    return out


def describe(before,p,labels,dist,relative):
    db={}
    for label,mask in (("stable",before==1.),("critical",(before>0)&(before<1)),("absent",before==0)):
        db["n_"+label]=int(mask.sum())
        if mask.any():
            db[label+"_mean_p"]=float(np.mean(p[mask]))
            db[label+"_class_same"]=float(np.mean(p[mask]==1. if label=="stable" else p[mask]==0. if label=="absent" else (p[mask]>0)&(p[mask]<1)))
            db[label+"_change_abs"]=float(np.mean(np.abs(p[mask]-before[mask])))
    if labels is not None:
        db.update(predict(labels,p,dist,relative))
    return db


def stamp(row):
    return {k:row[k] for k in ("unit","candidate_id","cluster","stage","subset","target_system","source","target_mapping")}


def one(row):
    attrs=stamp(row)
    start=time.perf_counter()
    try:
        s=structure(row)
        expected=aligned_graph(row)
        attrs.update(n_atoms=len(s),n_periodic_edges=len(gkeys(expected)),sg=expected.space_group,
                     elements=sorted(set(expected.symbols)))
        measured=detect(s,.01)
        attrs.update(observed_sg=measured["group"],observed_system=measured["system"])
        geometry,shift=wrap(s,np.zeros_like(s.frac_coords))
        base,radii,initial=readout(geometry,shift,keep_shell=True)
        target=gkeys(expected)
        base_sketch={k for e in base for k in e}
        shell={k for k,(d,_w) in initial.items() if abs(d-min(10.,max(radii[k[0]],radii[k[1]])*(1-np.log(.2))**(1./6.)))<=.35}
        universe=sorted(target|base_sketch|shell)
        labels=None if row["target_mapping"]=="NO_TRAJECTORY_IMAGE_GAUGE" else np.array([e in target for e in universe],bool)
        distances=score_distances(s,universe,radii)
        dist=np.array([distances[x][0] for x in universe])
        relative=np.array([distances[x][1] for x in universe])
        before=np.array([sum(e in base[i] for i in REFI)/len(REFI) for e in universe])
    except Exception as e:
        result=dict(**attrs,status="FAIL_BASE",error=f"{type(e).__name__}: {e}",traceback=traceback.format_exc(),
                    n_assignments=len(SCALES)*REPEATS,elapsed_s=time.perf_counter()-start)
        save(OUT/"perturb_units"/(row["unit"]+".failure.json"),result)
        return result,[],[]
    fit_cache={}
    base_ref=Graph(expected.symbols,sorted(base[FIXED]))

    def exact(edges,target_graph,name):
        immutable=tuple(sorted(edges))
        key=name,immutable
        if key not in fit_cache:
            fit_cache[key]=relation(target_graph,Graph(expected.symbols,immutable),seconds=.35,budget=3500)[0]
        return fit_cache[key]

    generated=0
    stats=[]
    edge_rows=[]
    base_flags=np.array([bits_for(k,base) for k in universe])
    baseline_class=["stable" if p==1. else "absent" if p==0 else "critical" for p in before]
    info={"identity":attrs,"grid":GRID,"RNG":"SeedSequence PCG64; word order SHA256(unit) big-endian",
          "bits":"bit rep*11 + grid_index, little-endian integer", 
          "unperturbed":{repr(k):bits_for(k,base) for k in universe},
          "universe":universe,
          "target_in_original_gauge":sorted(target),
          "metrics_include_target_mapping":labels is not None}
    raw_path=OUT/"perturb_units"/(row["unit"]+".jsonl.gz")
    with gzip.open(raw_path,"xt") as f:
        f.write(jdump(info)+"\n")
        for mode,indices in (("parameter",HELDI),("parameter_stress",STRESSI),("reference",REFI)):
            p=np.array([sum(e in base[j] for j in indices)/len(indices) for e in universe])
            target_=[exact(base[j],expected,"target") for j in indices]
            observed=[exact(base[j],base_ref,"base") for j in indices]
            stats.append(dict(**attrs,mode=mode,scale_A=0.,valid_reps=1,expected_reps=1,grid_n=len(indices), 
                              equiv_target=target_.count("EQUIVALENT")/len(indices),equiv_baseline=observed.count("EQUIVALENT")/len(indices),
                              n_unknown_target=sum(x.startswith("INCONCLUSIVE") for x in target_),
                              new_edges=0.,**describe(before,p,labels,dist,relative)))
        settings=[(i,x,None,"iid") for i,x in enumerate(SCALES)]
        if row.get("symmetry_ops"):
            settings.append((5,.01,load(row["symmetry_ops"]),"correlated_orbit"))
        for i,sd,orbit,kind in settings:
            observed={}
            failures=[]
            labels_to_target=default_metrics()
            rms=[]
            active=0
            for rep in range(REPEATS):
                try:
                    df,measured=displacement(s,row["unit"],sd,i,rep,orbit)
                    new,gauge=wrap(s,df)
                    outputs,_,_=readout(new,gauge)
                    rms.append(measured)
                    active|=1<<rep
                    for j,edges in enumerate(outputs):
                        obs=labels_to_target[GRID[j]]
                        obs["target"][exact(edges,expected,"target")]+=1
                        obs["base"][exact(edges,base_ref,"base")]+=1
                        obs["oob"]+=len(edges-set(universe))
                        for e in edges:
                            observed[e]=observed.get(e,0)|(1<<(rep*len(GRID)+j))
                except Exception as e:
                    failures.append(dict(repetition=rep,error=f"{type(e).__name__}: {e}"))
            valid=active.bit_count()
            generated+=valid
            f.write(jdump(dict(kind=kind,scale_A=sd,scale_index=i,valid_reps=active,failures=failures,
                                actual_coordinate_rms_A=rms,edges=[[list(e[:2]),e[2],str(bitmap)] for e,bitmap in sorted(observed.items())],
                                graph_summary=labels_to_target))+"\n")
            if not valid:
                for mode,indices in MODES.items():
                    stats.append(dict(**attrs,mode=kind+"_"+mode,scale_A=sd,valid_reps=0,expected_reps=REPEATS,
                                      grid_n=len(indices),equiv_target=0.,equiv_baseline=0.))
                continue
            valid_bits=sum(1<<(rep*len(GRID)+j) for rep in range(REPEATS) if active>>rep&1 for j in range(len(GRID)))
            base_matrices=np.array([int(value)*sum(1<<(rep*len(GRID)) for rep in range(REPEATS)) for value in base_flags],object)
            for mode,indices in MODES.items():
                mask=masks(indices,REPEATS)&valid_bits
                p=np.array([(observed.get(e,0)&mask).bit_count()/(valid*len(indices)) for e in universe])
                base_flips=[((observed.get(e,0)^int(original))&mask).bit_count()
                            for e,original in zip(universe,base_matrices,strict=True)]
                counter=Counter()
                anchor=Counter()
                oob=0
                for j in indices:
                    summary=labels_to_target[GRID[j]]
                    counter.update(summary["target"])
                    anchor.update(summary["base"])
                    oob+=summary["oob"]
                stats.append(dict(**attrs,mode=kind+"_"+mode,scale_A=sd,valid_reps=valid,expected_reps=REPEATS,grid_n=len(indices),
                                  equiv_target=counter["EQUIVALENT"]/(len(indices)*REPEATS),
                                  equiv_baseline=anchor["EQUIVALENT"]/(len(indices)*REPEATS),
                                  n_unknown_target=sum(v for k,v in counter.items() if k.startswith("INCONCLUSIVE")),
                                  edge_flip=float(np.mean(base_flips)/(valid*len(indices))) if universe else None,
                                  mean_coord_rms_A=float(np.mean(rms)),new_edges=oob/(valid*len(indices)),
                                  **describe(before,p,labels,dist,relative)))
                if mode=="joint":
                    for j,e in enumerate(universe):
                        edge_rows.append(dict(**attrs,scale_A=sd,perturbation=kind,i=e[0],j=e[1],voltage=e[2],
                                               target=e in target if labels is not None else None,
                                               baseline_class=baseline_class[j],p0=before[j],p_joint=p[j],
                                               p_fixed=(observed.get(e,0)&masks((FIXED,),REPEATS)&valid_bits).bit_count()/valid,
                                               p_external=(observed.get(e,0)&masks(STRESSI,REPEATS)&valid_bits).bit_count()/(valid*2),
                                               raw_distance_A=dist[j],locally_scaled_distance=relative[j],
                                               valid_reps=valid,hold_grid_count=len(HELDI),
                                               element_pair="-".join(sorted((expected.symbols[e[0]],expected.symbols[e[1]])))))
    return dict(**attrs,status="PASS",n_edges_candidates=len(universe),n_targets=len(target),n_valid=generated,
                n_assignments=len(settings)*REPEATS,elapsed_s=time.perf_counter()-start),stats,edge_rows


def default_metrics():
    return {v:dict(target=Counter(),base=Counter(),oob=0) for v in GRID}


def smoke(rows):
    ids=("M0-0006-S0","M1-0104-S1","A-CIF-01-original","A-CIF-09-S0","M0-0006-S2","A-CIF-07-S1")
    by={r["unit"]:r for r in rows}
    found=[]
    for unit in ids:
        r=by[unit]
        s=structure(r)
        frames=[np.zeros_like(s.frac_coords)]
        for rep in (0,1):
            x,_=displacement(s,unit,.01,2,rep)
            frames.append(x)
        for j,frame in enumerate(frames):
            wrapped,n=wrap(s,frame)
            native,_,_=readout(wrapped,n,keep_shell=True)
            check_native(wrapped,n,native)
            found.append(dict(unit=unit,pose=j,comparisons=len(GRID),status="PASS"))
    save(OUT/"perturbation_native_smoke.json",found)
    return found


def main():
    warnings.filterwarnings("ignore")
    rows=from_archive()
    tests=smoke(rows)
    if len(tests)!=18:
        raise ValueError("native smoke incomplete")
    (OUT/"perturb_units").mkdir()
    outcomes=[]
    scalars=[]
    edge_rows=[]
    with ProcessPoolExecutor(max_workers=14) as pool,(OUT/"B_progress.jsonl").open("x",buffering=1) as f:
        for i,(r,one_stats,edges) in enumerate(pool.map(one,rows),1):
            f.write(jdump(r)+"\n")
            outcomes.append(r)
            scalars.extend(one_stats)
            edge_rows.extend(edges)
            if i%10==0 or i==len(rows):
                print(i,r["unit"],r["status"],round(r["elapsed_s"],1),flush=True)
    store(OUT/"perturbation_status.csv",outcomes)
    store(OUT/"edge_confidence_robustness.csv",scalars)
    store(OUT/"edge_perturbation.csv",edge_rows)
    save(OUT/"B_stage_receipt.json",dict(units=len(outcomes),counts=Counter(r["status"] for r in outcomes),
         planned=sum(r["n_assignments"] for r in outcomes),completed=sum(r.get("n_valid",0) for r in outcomes),
         native_parity=len(tests)*len(GRID),n_edge_summary=len(edge_rows)))


if __name__=="__main__":
    main()
