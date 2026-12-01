"""Audit the first token C2 would exclude along each already saved trajectory."""
import sys
from benchmark import p16
from mask30 import Masks,Prefix

from core115 import *


def reason(prefix,t,word,g,remaining,masks,support):
    if not support:
        return "empty C2 support"
    phase=prefix.phase
    covered=prefix.coverage_bits.bit_count()
    if word=="<":
        return "premature EOS with uncovered nodes" if covered<prefix.n else "EOS away from completed edge"
    if word in g.indices and phase in ("atoms","edge","second") and g.indices[word]>=prefix.n:
        return "endpoint references unavailable node"
    if t in masks.allowed_ids(prefix,415) and remaining<415:
        return "insufficient remaining coverage budget"
    return "lexical or edge-phase mismatch"


def main(stage):
    cfg=read(M/"experiment_lock.json")["config"]
    words=read((P108/cfg["files"]["vocabulary"]).resolve())
    grammar=p16.p15.Grammar(words)
    mask=Masks(grammar)
    raw=[("C0",r) for r in read(D/stage/"generated.json")]+[("C2",r) for r in read(P113/"data"/stage/"generated.json") if r["method"]=="MLE"]
    records=[]
    c=defaultdict(Counter)
    for dec,r in raw:
        p=Prefix(grammar)
        start=r["prompt"]
        ids=r["token_ids"][:r["logical_tokens"]]
        assert ids[:len(start)]==start
        category="no prefix violation"
        position=None
        phase=None
        nodes=None
        covered=None
        stopped_word=None
        for i,t in enumerate(ids):
            support=mask.allowed_ids(p,415-i)
            word=grammar.itos[t]
            if t not in support:
                assert i>=len(start)
                category=reason(p,t,word,grammar,415-i,mask,support)
                position=i
                phase=p.phase
                nodes=p.n
                covered=p.coverage_bits.bit_count()
                stopped_word=word
                break
            p.append(word)
            if word=="<":break
        if dec=="C2":
            assert category=="no prefix violation" or (category=="empty C2 support" and r["terminal"]=="C2_TERMINATED")
        records.append(dict(decode=dec,id=r["record_id"],training_seed=r["training_seed"],target=r["target_id"],
                            reason=category,position=position,phase=phase,nodes=nodes,covered=covered,token=stopped_word,
                            terminal=r["terminal"]))
        c[dec][category]+=1
    emit(D/stage/"prefix_violations.csv",records)
    save(D/stage/"prefix_violation_summary.json",{k:dict(x) for k,x in c.items()})
    print(stage,dict(c),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
