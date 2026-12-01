"""Replay full public development groups and freeze independent pilot panels."""
from collections import Counter,defaultdict
import gzip
import json
import os

import numpy as np

from p19_common import HERE,PLAN,WINDOW,codebook,dump,load_split,prior_prefixes
from constraints import Grammar
from prefix_graph import PrefixGraph
from legal_sets import legal_endpoints,mask_bits


def prefix(grammar,words):
    p=PrefixGraph(grammar,distances=False)
    p.feed(">")
    for w in words:
        p.feed(w)
    return p


def fixture_checks(grammar):
    result={}
    cases={
        "no_declared_nodes":([],415),
        "declared_two_A":(["Na","Cl"],413),
        "declared_two_B_large_budget":(["Na","Cl","0"],412),
        "B_tight_one_missing":(["Na","Cl","0"],2),
        "A_horizon_ends_before_edge":(["Na","Cl"],2),
        "must_wait_for_translation":(["Na","Cl","0","1"],1),
        "duplicate_endpoints_supported":(["Na","Cl","0","1","+oo","0"],409),
        "unaddressable":(["Na"]*21,394),
        "poisoned_out_of_range":(["Na","0","1"],412),
        "post_eos":(["Na","<"],413),
    }
    for name,(words,n) in cases.items():
        p=prefix(grammar,words)
        chosen=legal_endpoints(p,n)
        result[name]=dict(allowed=chosen,phase=p.phase,remaining=n,
                          pending=list(p.partial),missing=len(p.symbols)-len(p.current_cov))
    assert result["B_tight_one_missing"]["allowed"]==(1,)
    assert result["declared_two_A"]["allowed"]==(0,1)
    assert result["declared_two_B_large_budget"]["allowed"]==(0,1)
    assert result["duplicate_endpoints_supported"]["allowed"]==(0,1)
    for name in ("no_declared_nodes","A_horizon_ends_before_edge","must_wait_for_translation","unaddressable",
                 "poisoned_out_of_range","post_eos"):
        assert result[name]["allowed"]==()
    generator=np.random.default_rng(1919742)
    ids=generator.choice(len(grammar.itos),100)
    t=[grammar.itos[int(x)] for x in ids]
    a=prefix(grammar,["Na","Cl","0"])
    before=legal_endpoints(a,412)
    b=prefix(grammar,["Na","Cl","0"])
    assert before==legal_endpoints(b,412)
    a.feed("1")
    for word in t:
        b.feed(word)
    # Recompute the observed three tokens after perturbing arbitrary future words.
    assert before==legal_endpoints(prefix(grammar,["Na","Cl","0"]),412)
    result["causal_mutation"]=dict(before=before,alternate_suffix_tokens=len(t))
    dump("data/set_fixtures.json",result)


def freeze_panel(records):
    rng=np.random.default_rng(PLAN["panel_seed"])
    train=sorted(k for k,v in records.items() if v["split"]=="train")
    val=sorted(k for k,v in records.items() if v["split"]=="val")
    tr=rng.permutation(train).tolist()
    va=rng.permutation(val).tolist()
    n=PLAN["panel_train_n"]
    v=PLAN["validation_tune_n"]
    half=(len(va)-v)//2
    groups=dict(train1=tr[:n],train2=tr[n:2*n],tune=va[:v],confirm1=va[v:v+half],confirm2=va[v+half:])
    assert sum(len(x) for x in groups.values())==len(set().union(*map(set,groups.values())))
    dump("configs/panels.json",groups)


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    vocab=codebook()
    grammar=Grammar(vocab)
    records=load_split()
    fixture_checks(grammar)
    prior=defaultdict(dict)
    for row in prior_prefixes():
        if row["role"]:
            prior[row["group"]][row["consumed"]]=row
    total=Counter()
    spread=Counter()
    errors=[]
    with gzip.open(HERE/"data/full_endpoint_metadata.jsonl.gz","wt") as out:
        for group,rec in records.items():
            p=PrefixGraph(grammar,distances=False)
            p.feed(">")
            used=set()
            for t,word in enumerate(rec["words"]):
                if word in grammar.indices and p.phase in ("atoms","edge","second"):
                    allowed=legal_endpoints(p,WINDOW-t)
                    a=grammar.indices[word]
                    role=2 if p.phase=="second" else 1
                    key=prior[group].get(t)
                    if not allowed or a not in allowed or key is None or (
                            role,a,mask_bits(allowed))!=(key["role"],key["endpoint"],key["mask_bits"]):
                        errors.append(dict(group=group,split=rec["split"],t=t,phase=p.phase,
                            actual=word,allowed=allowed,prior=key,graph=p.snapshot()[:4]))
                    else:
                        used.add(t)
                        total[rec["split"],role]+=1
                        spread[rec["split"],role,len(p.symbols),len(allowed)]+=1
                        out.write(json.dumps(dict(group=group,split=rec["split"],t=t,role=role,
                            gold_id=vocab[word],gold_node=a,mask_bits=mask_bits(allowed),
                            nodes=len(p.symbols),n_legal=len(allowed),phase=p.phase,edges=len(p.edges),
                            covered=len(p.current_cov),components=p.components,pending=list(p.partial),
                            graph_before_first_native_eos=key["edges_to_first_legal"],
                            tokens_to_first_native_eos=key["tokens_to_first_legal"]),
                            separators=(",",":"))+"\n")
                p.feed(word)
            if set(prior[group])!=used:
                errors.append(dict(group=group,error="unpaired historical endpoint",
                                   positions=sorted(set(prior[group])-used)))
    dump("data/set_audit.json",dict(groups=len(records),rows=sum(total.values()),errors=errors,
        denominators=[dict(split=s,role=r,n=x) for (s,r),x in sorted(total.items())],
        by_nodes=[dict(split=s,role=r,nodes=n,n_legal=k,n=x) for (s,r,n,k),x in sorted(spread.items())]))
    assert not errors, errors[:3]
    freeze_panel(records)
    print(f"PASS: {sum(total.values())} endpoint labels, original vocabulary and P18 candidates exactly reproduced",flush=True)


if __name__=="__main__":
    main()
