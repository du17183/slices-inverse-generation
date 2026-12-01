"""Build the frozen E2/E3 and reference catalogues for complete P97 cells."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from functools import lru_cache
from pathlib import Path
import math
import os
import time
import warnings

import numpy as np
from pymatgen.core import Structure
from common97 import *
from rematch96 import common_bank
from reference65 import matcher,pair
import graph65
from geometry38 import metric,profile
from resample65 import catalogue


@lru_cache(maxsize=183)
def structures(formula):
    out=[]
    for ref in common_bank().get(formula,[]):
        try:
            match_structure=Structure.from_str(ref["cif"],fmt="cif")
        except (ValueError,ArithmeticError,RuntimeError,IndexError,KeyError) as exc:
            out.append((ref,None,repr(exc)))
        else:
            out.append((ref,match_structure,None))
    return out


def references(m,s,name):
    matches={}
    errors=[]
    for ref,v,e in structures(name):
        scopes=["common"]
        if "collection" in ref:
            scopes.append("union")
            if ref["collection"]=="supervised":
                scopes.append("supervised")
        if all(t in matches for t in scopes):
            continue
        if e:
            errors.extend((scope,ref["group"],e) for scope in scopes)
            continue
        try:
            eq,asym=pair(m,s,v)
        except (ValueError,RuntimeError,TypeError,ArithmeticError,IndexError) as exc:
            errors.extend((scope,ref["group"],repr(exc)) for scope in scopes)
            continue
        if eq:
            matches.update({r:ref["group"] for r in scopes if r not in matches})
        if asym:
            errors.extend((scope,ref["group"],"one_direction_only") for scope in scopes)
    return {scope:matches.get(scope) for scope in ("common","union","supervised")},sorted({t for t,_,_ in errors if t not in matches}),errors


def ingest(key):
    tape=[]
    k,arm,t=key.split("_")
    seed=int(k)
    ti=int(t[1:])-1
    roster=read(M/f"requests_{seed}_T{ti+1}.json")
    assert len(roster)==N
    for lower in range(0,N,BATCH):
        pack=read(T/"generation"/key/f"block_{lower:03d}.json")
        for g,q in zip(pack["records"],roster[lower:lower+BATCH],strict=True):
            i=q["candidate_id"]
            assert g["request_id"]==q["request_id"]
            rr=T/"reconstruction"/key/f"{i:04d}"/"receipt.json"
            r=read(rr)
            assert g["sample_id"]==r["sample_id"] and g["weight_sha"]==r["checkpoint_sha256"]
            assert hashlib.sha256(g["slices"].encode()).hexdigest()==r["input_sha256"]
            model=[]
            for p in ("ALIGNN","P0"):
                e=read(T/"proxies"/p/key/f"{i:04d}.json")
                assert e["sample_id"]==g["sample_id"] and e["input_cif"]==r["cif_sha256"]
                assert e["input_structure"]==r.get("structure_sha256")
                model.append(e)
            r.update(condition=TARG(ti),seed=seed,arm=arm,batch=q["batch_id"],rng=q["rng"],
                   system=q["target_system"],raw=g["slices"],tokens=g["content_tokens"],first_eos=g["first_eos"],
                   normal_readout=g["readout_status"]=="OK",dead_step=g["dead_step"],
                   masked_steps=g["masked_steps"],modified_tokens=g["changed_top_choice"],
                   graph_native=r["graph_native"],reasonable=r["status"]=="UNIQUE_CIF",p96_receipt=str(rr))
            for p,e in zip(("ALIGNN","P0"),model,strict=True):
                r[p]=e["prediction"]
                r[p+"_status"]=e["state"]
                r[p+"_seconds"]=e["wall_s"]
                r[p+"_asset"]=e["weights_sha"]
            tape.append(r)
    return tape


def TARG(i):
    return TARGETS[i]


def match(key):
    start=time.monotonic()
    warnings.filterwarnings("ignore",module="pymatgen")
    tape=ingest(key)
    mat=matcher()
    prior=defaultdict(list)
    groups={}
    graph_pool=defaultdict(list)
    profiles=[]
    for i,r in enumerate(tape):
        r.update(assoc=[],ref=dict(common=None,union=None,supervised=None),ref_unknown=[],unique=False,e2_group=None)
        if not r["reasonable"]:
            continue
        assert sha(r["structure_json"])==r["structure_sha256"] and sha(r["cif"])==r["cif_sha256"]
        st=Structure.from_dict(read(r["structure_json"]))
        name=st.composition.reduced_formula
        r.update(formula=name,nodes=len(st),elements=[x.symbol for x in st.composition.elements])
        r["ref"],r["ref_unknown"],r["reference_errors"]=references(mat,st,name)
        r["pair_unknown"]=[]
        for j,p in prior[name]:
            try:
                eq,one=pair(mat,st,p)
            except (ValueError,RuntimeError,TypeError,ArithmeticError,IndexError) as exc:
                r["pair_unknown"].append([j,repr(exc)])
                continue
            if eq:
                r["assoc"].append(j)
            if one:
                r["pair_unknown"].append([j,"one_direction_only"])
        prior[name].append((i,st))
        first=min((j for j in r["assoc"] if j in groups),default=i)
        groups.setdefault(first,[]).append(i)
        r["E3_rep"]=first
        if first==i:
            r["unique"]=True
            try: profiles.append(profile(st))
            except (ValueError,RuntimeError,TypeError,ArithmeticError,IndexError) as exc: r["geometry_profile_error"]=repr(exc)
        try:
            graph=graph65.graph(r["raw"])
            r["e2_unknown"]=[]
            for rep,candidate in graph_pool[graph.bucket]:
                result=graph65.equivalent(graph,candidate).verdict
                if result=="EQUAL":
                    r["e2_group"]=rep
                    break
                if result!="DIFFERENT":
                    r["e2_unknown"].append([rep,result])
            else:
                r["e2_group"]=i
                graph_pool[graph.bucket].append((i,graph))
        except (ValueError,AssertionError,ArithmeticError,RuntimeError,TypeError,IndexError,KeyError) as exc:
            r["e2_error"]=repr(exc)
    diversity=None
    if len(profiles)>1:
        d,_=metric(profiles)
        diversity=float(d[np.triu_indices(len(d),1)].mean())
    counts=dict(n=N,native=sum(bool(r["graph_native"]) for r in tape),native_unknown=sum(r["graph_native"] is None for r in tape),
        reasonable=sum(r["reasonable"] for r in tape),E3=len(groups),E2=sum(len(v) for v in graph_pool.values()),geometry_diversity=diversity,
        unique_compositions=len({r["formula"] for r in tape if r["reasonable"]}),
        nodes=Counter(str(r["nodes"]) for r in tape if r["reasonable"]),status=Counter(r["status"] for r in tape),
        nonCIF_params=sum(r["status"]=="PARAMETERIZED_FAMILY" for r in tape),e2_unknown=sum(bool(r.get("e2_unknown") or r.get("e2_error")) for r in tape),
        geometric_diagnostics=sum(r["status"]=="GEOMETRY_REJECTED" for r in tape),reconstruction_s=sum(r["physical_wall_s"] for r in tape),
        proxy_s={p:sum(r[f"{p}_seconds"] for r in tape) for p in ("ALIGNN","P0")})
    lookup=np.asarray([r["batch"] for r in tape],dtype=int)
    rng=np.random.default_rng(uid(tape[0]["seed"],"paired-sampling-groups"))
    W=rng.multinomial(N//BATCH,[BATCH/N]*(N//BATCH),size=4000)
    boots={}
    measures={}
    for p in ("ALIGNN","P0","BOTH"):
        for r in tape:
            a,b=r["ALIGNN"],r["P0"]
            eligible=r["reasonable"] and (a is not None and b is not None if p=="BOTH" else r[p] is not None)
            hit=eligible and (abs(a-r["target"])<=.35 and abs(b-r["target"])<=.35 if p=="BOTH" else abs(r[p]-r["target"])<=.35)
            r[f"{p}_hit"]=bool(hit) if eligible else None
        prepared=[r|dict(hit=bool(r[f"{p}_hit"])) for r in tape]
        x=catalogue(prepared,np.ones((1,N//BATCH),dtype=int),lookup,N,"common")
        b=catalogue(prepared,W,lookup,N,"common")
        by_expanded=catalogue(prepared,np.ones((1,N//BATCH),dtype=int),lookup,N,"union")
        pts={k:float(v[0]) for k,v in x.items()}
        for label,series in b.items():
            boots[p+"_"+label]=series
        reps=list(groups.items())
        values=np.asarray([r[p] for r in tape if r["reasonable"] and r.get(p) is not None]) if p!="BOTH" else np.asarray([])
        ch=sum(any(tape[j][f"{p}_hit"] is True for j in idx) for _,idx in reps)
        novel= [(i,idx) for i,idx in reps if not tape[i]["ref"]["common"] and "common" not in tape[i]["ref_unknown"]]
        nh=sum(any(tape[j][f"{p}_hit"] is True for j in idx) for _,idx in novel)
        measured=sum(r[f"{p}_hit"] is not None for r in tape)
        means=dict(mean=float(values.mean()),median=float(np.median(values)),mae=float(np.abs(values-tape[0]["target"]).mean()),
                   p10=float(np.quantile(values,.1)),p90=float(np.quantile(values,.9))) if values.size else {}
        measures[p]=dict(points=pts,expanded_novel=float(by_expanded["novel"][0]),n_measured=measured,
             n_unsupported=counts["reasonable"]-measured,n_hits=sum(r[f"{p}_hit"] is True for r in tape),
             hit_given_reasonable=sum(r[f"{p}_hit"] is True for r in tape)/counts["reasonable"] if counts["reasonable"] else None,
             hit_given_unique=ch/len(reps) if reps else None,hit_given_novel=nh/len(novel) if novel else None,
             n_novel_classes=len(novel),n_novel_hit=nh,**means)
        assert abs(pts["joint"]-100*nh/N)<1e-8
    pair_values=[(r["ALIGNN"],r["P0"],r["target"]) for r in tape if r["reasonable"] and r["ALIGNN"] is not None and r["P0"] is not None]
    both_hits=Counter(tuple(abs(x-t)<=.35 for x in (a,b)) for a,b,t in pair_values)
    disagreement=dict(n=len(pair_values),hit_pattern={str(k):v for k,v in both_hits.items()},
                      mean_abs_difference=float(np.mean([abs(a-b) for a,b,_ in pair_values])) if pair_values else None)
    asset=read(T/"generation"/key/"done.json")
    d=dict(case=key,seed=tape[0]["seed"],arm=tape[0]["arm"],target=tape[0]["target"],counts=counts,measures=measures,
           disagreement=disagreement,leased_card=asset["card"],generation_wall_s=asset["wall_s"],generation_blocks=asset["times"],
           peak_gpu_bytes=asset["peak_allocated_bytes"],struct_match_wall_s=time.monotonic()-start)
    np.savez_compressed(T/"analysis"/(key+"_bootstrap.npz"),**boots)
    dump(T/"analysis"/(key+"_requests.json"),tape)
    dump(T/"analysis"/(key+".json"),d)
    print("MATCH",key,counts["reasonable"],counts["E3"],flush=True)
    return d


def ready(key):
    for p in (T/"generation"/key/"done.json",):
        if not p.exists():
            return False
    return all(len(list((T/"proxies"/kind/key).glob("*.json")))==N for kind in ("ALIGNN","P0"))


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    verify(M/"formal_requests.sha256")
    (T/"analysis").mkdir(exist_ok=True)
    common_bank()
    start=time.monotonic()
    completed=[]
    assigned=set()
    tasks=set()
    keys=[cell_id(seed,arm,i) for seed in SEEDS for arm in ARMS for i in range(4)]
    with ProcessPoolExecutor(max_workers=6) as pool:
        while len(completed)<len(keys):
            for key in keys:
                if key in assigned:
                    continue
                p=T/"analysis"/(key+".json")
                if p.is_file():
                    completed.append(read(p))
                    assigned.add(key)
                elif ready(key):
                    tasks.add(pool.submit(match,key))
                    assigned.add(key)
            if tasks:
                done,tasks=wait(tasks,timeout=2,return_when=FIRST_COMPLETED)
                for t in done:
                    completed.append(t.result())
            else:
                if time.monotonic()-start>14400:
                    raise TimeoutError("No complete proxy cells by CPU analysis deadline")
                time.sleep(3)
    dump(M/"matching_done.json",dict(status="PASS",count=len(completed),wall_s=time.monotonic()-start))


if __name__=="__main__":
    main()
