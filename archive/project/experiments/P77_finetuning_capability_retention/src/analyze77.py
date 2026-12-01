"""Fixed paired request statistics, funnel, audited exposure and graph checks."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from difflib import SequenceMatcher
from functools import lru_cache
from itertools import permutations
from math import prod
from pathlib import Path
import argparse
import csv
import warnings

import numpy as np
from pymatgen.core import Composition,Structure
from sklearn.linear_model import Ridge
import statx
from data45 import get
from graph65 import graph,equivalent
from p65 import CA,P27
from reference65 import matcher,pair,raw_references
from common77 import OUT,OLD,cases,data,dump,read,sha,identities

warnings.filterwarnings("ignore",module="pymatgen")
DATA={}
LOCAL=defaultdict(list)
FREQUENCY={}
EXP_FIELDS=("train","val","test","pretrain_known","old1903","union23583")


def records(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


@lru_cache(maxsize=2048)
def reference(raw):
    return Structure.from_str(raw,fmt="cif")


@lru_cache(maxsize=16000)
def load_graph(text):
    try:
        return graph(text),None
    except (ValueError,KeyError,TypeError,IndexError) as exc:
        return None,repr(exc)


def graph_test(a,b):
    if a is None or b is None:
        return "UNAVAILABLE"
    try:
        return equivalent(a,b).verdict
    except (ValueError,ArithmeticError,TypeError,KeyError) as exc:
        return "ERROR "+repr(exc)


def init():
    statx.OUT=OUT
    for q in raw_references().values():
        statx.BANK[q["formula"]].append(q)
    rr=[r for r in statx.p76read(statx.TRAIN) if r["source"]=="project_train"]
    x=np.stack([statx.features(r["formula"]) for r in rr])
    statx.FEATURES=x.any(0)
    statx.RIDGE=Ridge(alpha=1).fit(x[:,statx.FEATURES],[float(r["target"]) for r in rr])
    canonical={r["Group_ID"]:r for r in records(CA)}
    for arm in ("train","val","test"):
        for s in records(P27/"data_manifest"/f"A_{arm}.csv"):
            r=canonical[s["Group_ID"]]
            assert s["CIF_SHA256"]==r["CIF_SHA256"]
            formula=Composition(r["Composition"]).reduced_formula
            LOCAL[formula].append(dict(group=s["Group_ID"],label=arm,energy=float(s["Energy"]),
                 cif=r["CIF"],slices=s["SLICES"]))
    train=get("A_train")
    schedule=np.load(OLD.parent/"P46_mtp_k2_replication/data/schedule_42.npy",allow_pickle=False)
    for step in (0,250,500,1000,2000):
        count=np.bincount(schedule[:step].ravel(),minlength=len(train))
        FREQUENCY[step]={r["group"]:int(count[i]) for i,r in enumerate(train)}


def link_rows(case):
    step=int(case[3:])
    if step in (0,2000):
        key="A0-T" if case.startswith("AT") else case[:2]
        historical=OLD/"statistics"/f"rows_{key}.json"
        assert sha(historical)==identities()[str(historical.relative_to(OLD))]
        rows=statx.subset(read(historical),-1.)
        src=OLD/"reconstruction/results"/key
        paths=[src/f"{r['candidate_id']:04}.json" for r in data()]
    else:
        statx.match_once(case,300)
        rows=read(OUT/"statistics"/f"rows_{case}.json")
        src=OUT/"reconstruction/results"/case
        paths=[src/f"{i:04}.json" for i in range(len(rows))]
    assert [x["request"] for x in rows]==[x["request_id"] for x in data()]
    return rows,paths


def e3_groups(rows):
    excluded=set()
    indices=defaultdict(list)
    for i,r in enumerate(rows):
        for j in r["assoc"]:
            indices[j].append(i)
    for i,r in enumerate(rows):
        if r["reasonable"] and i not in excluded:
            members=[i,*[j for j in indices[i] if j not in excluded]]
            excluded.update(members)
            yield i,members


def augmented(case):
    rows,paths=link_rows(case)
    m=matcher()
    step=int(case[3:])
    bucket=defaultdict(list)
    e2_groups=[]
    ok_graphs=0
    geo=[]
    for i,(r,p) in enumerate(zip(rows,paths,strict=True)):
        direct=read(p)
        assert direct["sample_id"]==r["id"]
        r["tokens"]=direct["content_tokens"]
        r["e2_group"]=None
        r["exposure"]={k:False for k in EXP_FIELDS}
        r["train_matches"]=[]
        if not r["reasonable"]:
            continue
        structure=Structure.from_dict(read(Path(direct["evidence_dir"])/direct["structure_json"]))
        text=direct["slices"]
        g,error=load_graph(text)
        r["e2_parse_failure"]=error
        r["e2_unresolved"]=[]
        if g is not None:
            ok_graphs+=1
            for rep,other in bucket[g.bucket]:
                v=graph_test(g,other)
                if v=="EQUAL":
                    r["e2_group"]=rep
                    break
                if v!="DIFFERENT":
                    r["e2_unresolved"].append((rep,v))
            if r["e2_group"] is None:
                r["e2_group"]=i
                bucket[g.bucket].append((i,g))
                e2_groups.append(i)
        matches=defaultdict(list)
        errors=[]
        for ref in LOCAL[r["formula"]]:
            try:
                fit,asym=pair(m,structure,reference(ref["cif"]))
                if asym:
                    errors.append((ref["group"],"one-direction-only"))
                if fit:
                    matches[ref["label"]].append(ref["group"])
                    if ref["label"]=="train":
                        z,_=load_graph(ref["slices"])
                        r["train_matches"].append(dict(group=ref["group"],training_draws_through_step=FREQUENCY[step][ref["group"]],
                            target_eform=ref["energy"],exact_slices=text.split()==ref["slices"].split(),
                            token_similarity=SequenceMatcher(a=text.split(),b=ref["slices"].split(),autojunk=False).ratio(),
                            e2=graph_test(g,z),e3=True))
            except (ValueError,RuntimeError,IndexError) as exc:
                errors.append((ref["group"],repr(exc)))
        r["exposure"].update({k:bool(matches[k]) for k in ("train","val","test")})
        r["exposure"].update(pretrain_known=bool(r["ref"]["supervised"]),
            old1903=bool(r["ref"]["supervised"]),union23583=bool(r["ref"]["union"]))
        r["exposure_matching_errors"]=errors
        r["local_reference_witnesses"]=dict(matches)
    grouped=list(e3_groups(rows))
    for i,_ in grouped:
        direct=read(paths[i])
        s=Structure.from_dict(read(Path(direct["evidence_dir"])/direct["structure_json"]))
        try:
            geo.append(statx.profile(s))
        except (ValueError,RuntimeError) as e:
            rows[i]["geo_error_p77"]=repr(e)
    distances=None
    if len(geo)>1:
        dist,_=statx.metric(geo)
        distances=float(dist[np.triu_indices(len(dist),k=1)].mean())
    counts=Counter(m["e2"] for r in rows for m in r["train_matches"])
    exact=sum(any(m["exact_slices"] for m in r["train_matches"]) for r in rows)
    repeat_types=sum(len(members)>1 for _,members in grouped)
    result=dict(e2_parseable=ok_graphs,e2_unique=len(e2_groups),e3_unique=len(grouped),e3_repeat_classes=repeat_types,
        geometry_mean=distances,geometry_n=len(geo),train_exact_token_rows=exact,train_match_witness_graphs=dict(counts),
        local_match_unresolved=sum(bool(r.get("exposure_matching_errors")) for r in rows),
        e2_unresolved=sum(bool(r.get("e2_unresolved")) for r in rows))
    dump(OUT/"analysis"/f"rows_{case}.json",rows)
    dump(OUT/"analysis"/f"graph_{case}.json",result)
    print("MATCHED",case,result,flush=True)
    return case


def shapley(x,y):
    names=tuple(x)
    contributions={k:0. for k in names}
    order=list(permutations(names))
    for perm in order:
        state=dict(x)
        for k in perm:
            old=prod(state.values())
            state[k]=y[k]
            contributions[k]+=100*(prod(state.values())-old)/len(order)
    assert abs(sum(contributions.values())-100*(prod(y.values())-prod(x.values())))<1e-8
    return contributions


def arm(rows,case):
    grouped=list(e3_groups(rows))
    n=len(rows)
    nr=sum(r["reasonable"] for r in rows)
    nu=len(grouped)
    old=[(i,js) for i,js in grouped if not rows[i]["ref"]["supervised"] and "supervised" not in rows[i]["ref_unknown"]]
    window=lambda r,m:r[m] is not None and abs(r[m]+1)<=.35
    strict=len(old)
    w,l=statx.grouped_boot(rows,statx.DESIGN["bootstrap_seed"])
    stats={}
    boot={}
    for m in ("ALIGNN","P0"):
        point,draw=statx.get_tape(rows,m,.35,None,"supervised",w,l)
        expanded,_=statx.get_tape(rows,m,.35,None,"union",w,l,bootstrap=False)
        joint=sum(any(window(rows[j],m) for j in js) for _,js in old)
        assert abs(point["joint"]-100*joint/n)<1e-8 and abs(point["unique"]-100*nu/n)<1e-8
        selected=[r[m] for r in rows if r["reasonable"] and r[m] is not None]
        funnel=dict(r=nr/n,u=nu/nr if nr else 0,n=strict/nu if nu else 0,h=joint/strict if strict else 0)
        assert abs(100*prod(funnel.values())-point["joint"])<1e-8
        stats[m]=dict(**point,expanded_novel=expanded["novel"],expanded_joint=expanded["joint"],funnel=funnel,
            valid=len(selected),mae=float(np.mean([abs(v+1) for v in selected])) if selected else None)
        boot[m]=draw
    diag=read(OUT/"analysis"/f"graph_{case}.json")
    d=dict(n=n,reasonable=nr,unique=nu,novel=strict,exposure={k:100*sum(r["exposure"][k] for r in rows)/n for k in EXP_FIELDS},
        duplicate_pp=100*(nr-nu)/n,statuses=dict(Counter(r["status"] for r in rows)),
        mean_tokens=float(np.mean([r["tokens"] for r in rows])),composition_count=len({r["formula"] for r in rows if r["reasonable"]}),
        diag=diag,metrics=stats)
    return d,boot


def metrics(active):
    meta={}
    tape={}
    for key in active:
        rows=read(OUT/"analysis"/f"rows_{key}.json")
        meta[key],tape[key]=arm(rows,key)
    comparisons={}
    decompositions={}
    for key in active:
        if key in ("A0s0000","ATs0000"):
            continue
        candidates=["A0s0000","ATs0000"]
        final=key[:2]+"s2000"
        if final!=key and final in meta:
            candidates.append(final)
        prev=key[:2]+"s0250"
        if prev!=key and prev in meta and key.endswith(("0500","1000")):
            candidates.append(prev)
        if key.startswith("A3"):
            candidates.extend(k+key[2:] for k in ("A1","A2","A4"))
            candidates.extend(x for x in active if x.startswith("A2"))
        for a in dict.fromkeys(candidates):
            record={}
            factors={}
            for m in ("ALIGNN","P0"):
                c=meta[key]["metrics"][m]
                b=meta[a]["metrics"][m]
                record[m]={k:statx.compare([c[k],b[k]],[tape[key][m][k],tape[a][m][k]]) for k in ("reasonable","unique","novel","joint","hits")}
                factors[m]=shapley(b["funnel"],c["funnel"])
            comparisons[f"{key}_minus_{a}"]=record
            decompositions[f"{key}_minus_{a}"]=factors
    dump(OUT/"analysis/checkpoint_metrics.json",meta)
    dump(OUT/"analysis/comparisons.json",comparisons)
    dump(OUT/"analysis/decomposition.json",decompositions)
    print("METRICS",len(active),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("steps",type=int,nargs="+")
    a=p.parse_args()
    active=["A0s0000","ATs0000",*cases(2000)]
    for step in a.steps:
        active.extend(cases(step))
    remaining=[key for key in active if not (OUT/"analysis"/f"graph_{key}.json").exists()]
    if remaining:
        init()
        with ProcessPoolExecutor(max_workers=8) as pool:
            list(pool.map(augmented,remaining))
    metrics(active)


if __name__=="__main__":
    main()
