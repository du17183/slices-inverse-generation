"""Frozen structural metrics and explicit group-local deduplication."""
from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path
from scipy.cluster.hierarchy import fcluster,linkage
from scipy.spatial.distance import squareform
import json,math,sys,os,time
import numpy as np
from io111 import *

def num(v):
    return None if v is None or not np.isfinite(v) else float(v)

def same_comp(s,ref):
    from pymatgen.core import Composition
    a=s.composition.fractional_composition.get_el_amt_dict()
    b=Composition(Counter(ref)).fractional_composition.get_el_amt_dict()
    return a.keys()==b.keys() and all(abs(a[k]-b[k])<1e-8 for k in a)

def structure_hash(s):
    q=s.get_primitive_structure(tolerance=.25).get_reduced_structure()
    f=q.frac_coords
    labels=[str(x.species) for x in q]
    texts=[]
    for f0 in f:
        shifted=np.round((f-f0)%1,8)
        shifted%=1.
        texts.append(sorted([z,*map(float,x)] for z,x in zip(labels,shifted,strict=True)))
    return text_sha(json.dumps([np.round(q.lattice.matrix,8).tolist(),min(texts)],separators=(",",":")))

def map_jsonl(p):
    with p.open() as f:return {r["structure_sha256"]:r for r in map(json.loads,f)}

def prepare(stage):
    from pymatgen.core import Structure
    from geometry38 import profile,metric
    from reference65 import matcher,pair
    from collections import defaultdict
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    t=time.monotonic()
    root=D/stage
    work=root/"evaluation/work"
    raw=read(work/"endpoint_records.json")
    p0=map_jsonl(work/"p0/predictions.jsonl")
    alignn=map_jsonl(work/"alignn/predictions.jsonl")
    by=defaultdict(list)
    cache={}
    docs={}
    errors=[]
    m=matcher()
    for record in raw:
        g=record["geometry"]
        arr=g["structure_sha256"]
        st=pr=None
        hashed=None
        matches_comp=None
        eval_={}
        zero=None
        if g["valid"]:
            assert sha(g["cif"])==g["cif_sha256"] and sha(g["structure_json"])==arr
            eval_=alignn[arr]
            zero=p0[arr]["P0"]
            assert eval_["structure_sha256"]==arr
            if arr not in cache:
                st=Structure.from_dict(read(g["structure_json"]))
                try:
                    pr=profile(st)
                    hashed=structure_hash(st)
                except (ValueError, RuntimeError, TypeError, IndexError, ArithmeticError) as exc:
                    errors.append(dict(record=record["row_id"],stage="fingerprint_or_standard",error=repr(exc)))
                cache[arr]=(st,pr,hashed)
            st,pr,hashed=cache[arr]
            matches_comp=same_comp(st,record["atom_symbols"])
        z=record["condition"]["formation_energy_per_atom"]
        valid=bool(g["valid"] and matches_comp)
        ps=abs(z-zero) if valid and zero is not None else None
        q=math.exp(-ps/.35) if ps is not None else None
        ep=eval_.get("eform")
        gp=eval_.get("gap")
        ee=abs(ep-z) if valid and ep is not None else None
        ge=abs(gp-record["reference_gap"]) if valid and gp is not None else None
        row=dict(id=record["row_id"],target_id=record["target_id"],draw=record["draw_index"],
          seed=record["sampling_seed"],policy=record["policy"],valid=valid,parsed=g["parsed"],native=g["native_valid"] is True,
          relax=g.get("relax_converged") is True,geometry_status=g["status"],composition=record["composition"],system=record["target_system"],
          composition_match=matches_comp,cif=g["cif"],cif_sha=g["cif_sha256"],standard_sha=hashed,
          geom_sha=arr,P0=zero,P0_error=ps,score=q,eform=ep,gap=gp,target=z,reference_gap=record["reference_gap"],
          eform_error=ee,gap_error=ge,eform_hit=ee is not None and ee<=.35,
          gap_hit=ge is not None and ge<=.50,joint=ee is not None and ge is not None and ee<=.35 and ge<=.50,
          fingerprint=bool(pr is not None),terminal=record["terminal"],completion_s=record["completion_s"],
          raw_logical_tokens=record["logical_tokens"],prompt_len=len(record["prompt"]))
        by[record["target_id"],record["policy"],record["sampling_seed"]].append(row)
        docs[arr]=g["structure_json"]
    result=[]
    fingerprints={}
    e3_cache={}
    for (target,policy,seed),rs in sorted(by.items()):
        rs.sort(key=lambda x:x["draw"])
        n=len(rs)
        assert set(r["draw"] for r in rs)==set(range(n))
        finite=[i for i,r in enumerate(rs) if r["valid"] and r["fingerprint"]]
        jumps=np.zeros((n,n))
        angles=np.full((n,n), -1., dtype=float)
        if finite:
            p=[cache[rs[i]["geom_sha"]][1] for i in finite]
            a,b=metric(p)
            a=np.clip((a+a.T)/2,0.,1.);np.fill_diagonal(a,0.)
            jumps[np.ix_(finite,finite)]=a
            angles[np.ix_(finite,finite)]=np.where(np.isfinite(b),b,-1.)
            classes=fcluster(linkage(squareform(a,checks=True),method="complete"),.20,criterion="distance") if len(a)>1 else [1]
            for i,cl in zip(finite,classes,strict=True):rs[i]["cluster"]=int(cl)
        reps=[]
        for x in rs:
            x["e3"]=None
            if not x["valid"]:continue
            for ix,v0 in enumerate(reps):
                k=tuple(sorted((x["geom_sha"],v0)))
                if k[0]==k[1]:same=True
                elif k in e3_cache:same=e3_cache[k]
                else:
                    try:
                        is_match,one=pair(m,cache[k[0]][0],cache[k[1]][0])
                        same=bool(is_match)
                        if one:errors.append(dict(record=x["id"],stage="one_direction_structure_match",error="one direction"))
                    except (ValueError,RuntimeError,TypeError,IndexError,ArithmeticError) as exc:
                        same=False
                        errors.append(dict(record=x["id"],stage="E3",error=repr(exc)))
                    e3_cache[k]=same
                if same:
                    x["e3"]=ix;break
            if x["e3"] is None:x["e3"]=len(reps);reps.append(x["geom_sha"])
        result.append(dict(target_id=target,policy=policy,seed=seed,rows=rs,distance=jumps.tolist(),angle_distance=angles.tolist(),
            pool_e3=len(reps),pool_clusters=len({r["cluster"] for r in rs if "cluster" in r}),
            targets_with_fingerprint=len(finite)))
    for v,(_,pr,_) in cache.items():
        if pr is not None:
            fingerprints[v]=pr
    path=root/"fingerprints.npz"
    fps=list(fingerprints)
    if not fps:raise ValueError("No valid structure fingerprints")
    a,b,c,d=map(np.asarray,zip(*(fingerprints[k] for k in fps),strict=True))
    np.savez_compressed(path,structure_sha=np.asarray(fps),rdf=a,element=b,volume=c,angles=d)
    save(root/"pools.json",result)
    if errors:emit(root/"metric_errors.csv",errors)
    save(root/"metric_receipt.json",dict(seconds=time.monotonic()-t,pools=len(result),requests=len(raw),fp_sha=sha(path),
              structure_identities=len(cache),errors=len(errors),composition_mismatch=sum(r["composition_match"] is False
                      for g in result for r in g["rows"])))
    print(stage,"METRICS",len(raw),len(result),len(errors),time.monotonic()-t,flush=True)

if __name__=="__main__":prepare(sys.argv[1])
