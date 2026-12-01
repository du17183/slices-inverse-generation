"""Apply the frozen P77 structural witnesses with an explicit checkpoint step.

The body follows P77 augmented() unchanged except for the phase/step arguments.
"""
from collections import Counter,defaultdict
from difflib import SequenceMatcher
from pathlib import Path
import numpy as np
from pymatgen.core import Structure
from analyze77 import e3_groups,graph_test,load_graph,matcher,reference,pair,EXP_FIELDS
import analyze77
from common81 import read,dump

def augmented(case,step,root):
    rows,paths=analyze77.link_rows(case)
    m=matcher()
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
        for ref in analyze77.LOCAL[r["formula"]]:
            try:
                fit,asym=pair(m,structure,reference(ref["cif"]))
                if asym:
                    errors.append((ref["group"],"one-direction-only"))
                if fit:
                    matches[ref["label"]].append(ref["group"])
                    if ref["label"]=="train":
                        z,_=load_graph(ref["slices"])
                        r["train_matches"].append(dict(group=ref["group"],training_draws_through_step=analyze77.FREQUENCY[step][ref["group"]],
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
            geo.append(analyze77.statx.profile(s))
        except (ValueError,RuntimeError) as e:
            rows[i]["geo_error_p77"]=repr(e)
    distances=None
    if len(geo)>1:
        dist,_=analyze77.statx.metric(geo)
        distances=float(dist[np.triu_indices(len(dist),k=1)].mean())
    counts=Counter(m["e2"] for r in rows for m in r["train_matches"])
    exact=sum(any(m["exact_slices"] for m in r["train_matches"]) for r in rows)
    repeat_types=sum(len(members)>1 for _,members in grouped)
    result=dict(e2_parseable=ok_graphs,e2_unique=len(e2_groups),e3_unique=len(grouped),e3_repeat_classes=repeat_types,
        geometry_mean=distances,geometry_n=len(geo),train_exact_token_rows=exact,train_match_witness_graphs=dict(counts),
        local_match_unresolved=sum(bool(r.get("exposure_matching_errors")) for r in rows),
        e2_unresolved=sum(bool(r.get("e2_unresolved")) for r in rows))
    dump(root/"analysis"/f"rows_{case}.json",rows)
    dump(root/"analysis"/f"graph_{case}.json",result)
    print("MATCHED",case,result,flush=True)
    return case

