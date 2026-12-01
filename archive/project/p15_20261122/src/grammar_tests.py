"""Exercise the stock parser and independent guards on fixtures and all certified endpoints."""
import csv
import json

import numpy as np
from slices.core import SLICES

from audit import P14, P15, dump, parse, read_jsonl
from constraints import Grammar, State


def main():
    v=json.loads((P14/"experiments/baseline_eform_seed42/vocab.json").read_text())["stoi"]
    d=SLICES(relax_model="none")
    g=Grammar(v)
    train=[]
    for s in ("train","val","test"):
        train.extend(r["SLICES"].strip() for r in csv.DictReader((P14/f"data/splits/{s}.csv").open()))
    real=[r["corrected_slices"] for r in read_jsonl(P15/"data/P15_sample_ledger.jsonl") if r["native_graph"]]
    # Prefer a compact native-valid reference with multiple species and a proven non-self edge.
    good=next(t for t in train if len(t.split())<70 and d.check_SLICES(t,strategy=4,dupli_check=False) and
              any(u!=v for u,v,_ in parse(t.split())[3]))
    ws=good.split()
    _,b,e,edges,_=parse(ws)
    isolated=" ".join(ws[:b]+["Xe"]+ws[b:])
    u1,v1,t1=next((u,v,w) for u,v,w in edges if u!=v)
    reversed_duplicate=good+f" {v1} {u1} "+t1.translate(str.maketrans("+-","-+"))
    def test(t):
        strict=True
        try:
            parse(t.split())
        except (ValueError,AssertionError,StopIteration):
            strict=False
        try:
            d.from_SLICES(t,strategy=4,fix_duplicate_edge=True)
            raw_parser=True
        except Exception:
            raw_parser=False
        return dict(text=t,strict_lexical_parse=strict,raw_parser=raw_parser,
                    native=bool(d.check_SLICES(t,strategy=4,dupli_check=False)),
                    native_duplicate_strict=bool(d.check_SLICES(t,strategy=4,dupli_check=True)))
    cases={n:test(t) for n,t in {
        "native_positive":good, "isolated_appended_atom":isolated, "reversed_duplicate":reversed_duplicate,
        "incomplete_triplet":good+" 0", "long_image":good+" 0 0 oooo",
        "negative_endpoint":good+" 0 -1 +oo", "past_maximum_endpoint":good+f" 0 {len(e)} ooo",
        "zero_self_edge":good+" 0 0 ooo"}.items()}
    assert cases["native_positive"]["native"]
    assert not cases["isolated_appended_atom"]["native"]
    assert cases["reversed_duplicate"]["native"] and not cases["reversed_duplicate"]["native_duplicate_strict"]
    assert cases["incomplete_triplet"]["raw_parser"] and not cases["incomplete_triplet"]["strict_lexical_parse"]
    assert cases["long_image"]["raw_parser"] and not cases["long_image"]["strict_lexical_parse"]
    assert cases["negative_endpoint"]["raw_parser"] and not cases["negative_endpoint"]["strict_lexical_parse"]
    assert not cases["past_maximum_endpoint"]["raw_parser"]
    rejected=[]
    counts={}
    for name,cohort in (("dataset",train),("p14_native_pass",real)):
        counts[name]=dict(n=len(cohort),native=int(0),false_pruned=0,checked_steps=0)
        for i,t in enumerate(cohort):
            valid=g.native(t)
            counts[name]["native"]+=valid
            ws=t.split()
            if valid and len(ws)<415:
                ws=ws+["<"]
            state=State(g)
            for step,w in enumerate(ws):
                if w not in state.allowed(415-step,2):
                    rejected.append(dict(cohort=name,row=i,arm=2,step=step,word=w,native=valid,text=t))
                    counts[name]["false_pruned"]+=1
                    break
                if valid and w=="<" and w not in state.allowed(415-step,3):
                    rejected.append(dict(cohort=name,row=i,arm=3,step=step,word=w,native=valid,text=t))
                    counts[name]["false_pruned"]+=1
                    break
                state.append(w)
                counts[name]["checked_steps"]+=1
    # 21 nodes cannot all be covered by endpoint IDs 0..19, even with a full token budget.
    s=State(g)
    for w in ["Na"]*20:
        assert w in s.allowed(415-len(s.words),2)
        s.append(w)
    assert "Na" not in s.allowed(200,2)
    assert "<" not in s.allowed(200,1)
    # Arbitrary training-valid prefix reaches last edge label on the last token with no forced EOS.
    t=good.split()
    s=State(g)
    for i,w in enumerate(t):
        assert w in s.allowed(len(t)-i,2), (i,w)
        s.append(w)
    assert len(s.covered)==s.n
    dump("data/grammar_tests.json",dict(fixtures=cases,replay=counts,rejected=rejected,
                                       max_addressable_nodes=len(g.indices),state_tests=2))
    print(counts,flush=True)
    if rejected:
        raise RuntimeError("A real complete content path was pruned. See grammar_tests.json")


if __name__=="__main__":
    main()
