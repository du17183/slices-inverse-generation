"""Check every emitted C2 token and summarize nearest-neighbor geometry."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import os
import sys

from common101 import *


def audit(case):
    from constraints import Grammar
    from data45 import STOI
    from mask30 import Masks,Prefix
    g=Grammar(STOI)
    masker=Masks(g)
    result=[]
    ep=g.stoi["<"]
    for lo in range(0,N,BATCH):
        path=paths("formal",case)/f"block_{lo:03d}.json"
        packet=read(path)
        for q in packet["records"]:
            state=Prefix(g)
            actual=[]
            references=Counter()
            same_element_references=0
            n_edges=0
            masked_bad=0
            invalid=0
            for t,i in enumerate(q["token_ids"]):
                if state.phase=="ended":
                    assert i==ep
                    continue
                allowed=masker.allowed_ids(state,415-t)
                if not allowed:
                    assert q["dead_step"]==t and i==ep
                elif i not in allowed:
                    masked_bad+=1
                w=g.itos[i]
                if state.phase=="atoms" and w in g.elements:
                    actual.append(w)
                elif state.phase=="header" and w in g.elements:
                    actual.append(w)
                if state.phase in ("atoms","edge","second") and w in g.indices:
                    j=g.indices[w]
                    if j>=state.n:
                        invalid+=1
                    else:
                        references[j]+=1
                        same_element_references+=int(actual.count(actual[j])>1)
                if state.phase=="image":
                    n_edges+=int(w in g.labels)
                state.append(w)
            result.append(dict(sample_id=q["sample_id"],invalid_references=invalid,mask_disagreement=masked_bad,
                               edges=n_edges,endpoint_emissions=sum(references.values()),
                               repeated_reference_emissions=sum(n-1 for n in references.values()),
                               same_element_references=same_element_references,declared_nodes=len(actual)))
    assert len(result)==N
    dump(M/"prefix"/f"{case}.json",result)
    return dict(case=case,n=N,invalid=sum(q["invalid_references"] for q in result),
                mask_disagreement=sum(q["mask_disagreement"] for q in result))


def nearest(case):
    import numpy as np
    from geometry38 import metric,profile
    from pymatgen.core import Structure
    import graph65
    src=T/"analysis"/f"{case}_requests.json"
    data=read(src)
    chosen=[r for r in data if r["unique"]]
    values=[]
    failures=[]
    for r in chosen:
        try:
            values.append((r["sample_id"],profile(Structure.from_dict(read(r["structure_json"])))))
        except (ValueError,RuntimeError,ArithmeticError,TypeError,IndexError) as exc:
            failures.append(dict(sample_id=r["sample_id"],reason=repr(exc)))
    ret=dict(n=len(chosen),n_profiles=len(values),error=failures,p50=None,p95=None,mean=None,metric="frozen P38 geometry distance")
    if len(values)>1:
        ids,v=zip(*values,strict=True)
        d,_=metric(v)
        np.fill_diagonal(d,np.inf)
        jj=d.argmin(1)
        nn=d.min(1)
        ret.update(p50=float(np.quantile(nn,.5)),p95=float(np.quantile(nn,.95)),mean=float(nn.mean()),
                   distances=[dict(sample_id=i,nearest=ids[j],distance=float(a)) for i,j,a in zip(ids,jj,nn,strict=True)])
    pool=defaultdict(list)
    native=[]
    for r in data:
        if not r["graph_native"]:
            continue
        row=dict(sample_id=r["sample_id"],representative=None,unresolved=[])
        try:
            graph=graph65.graph(r["raw"])
            for rep,candidate in pool[graph.bucket]:
                verdict=graph65.equivalent(graph,candidate).verdict
                if verdict=="EQUAL":
                    row["representative"]=rep
                    break
                if verdict!="DIFFERENT":
                    row["unresolved"].append([rep,verdict])
            else:
                row["representative"]=r["sample_id"]
                pool[graph.bucket].append((r["sample_id"],graph))
        except (ValueError,AssertionError,ArithmeticError,RuntimeError,TypeError,IndexError,KeyError) as exc:
            row["error"]=repr(exc)
        native.append(row)
    e2=dict(groups=sum(len(v) for v in pool.values()),n_native=len(native),
            unresolved=sum(bool(r["unresolved"] or r.get("error")) for r in native),records=native)
    dump(M/"native_E2"/f"{case}.json",e2)
    dump(M/"nearest"/f"{case}.json",ret)
    return dict(case=case,n=len(chosen),n_profiles=len(values),n_failures=len(failures))


def main(stage):
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    cores=6
    if stage=="prefix":
        fn=audit
        receipt="prefix_audit_done"
    else:
        assert stage=="nearest"
        fn=nearest
        receipt="geometry_metrics_done"
    with ProcessPoolExecutor(max_workers=cores) as pool:
        checked=list(pool.map(fn,read(M/"cases.json")))
    dump(M/f"{receipt}.json",dict(evidence=checked))
    if stage=="prefix":
        assert not any(x["mask_disagreement"] for x in checked),checked


if __name__=="__main__":
    main(sys.argv[1])
