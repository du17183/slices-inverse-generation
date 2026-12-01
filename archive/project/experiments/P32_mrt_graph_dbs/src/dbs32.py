"""Native and grouped beam search on C2's unmodified legal successor set."""
from collections import Counter
from copy import copy
from dataclasses import dataclass
import math

import numpy as np

from constraints import Grammar,State
from io32 import BOS,EOS,STOI,VOCAB,WINDOW,DATA,dump,read,decode_completion


def extend(state,word):
    child=copy(state)
    child.covered=state.covered.copy()
    child.words=state.words.copy()
    child.keys=state.keys.copy()
    child.append(word)
    return child


@dataclass
class Beam:
    sequence: tuple
    state: State
    raw: float=0.
    score: float=0.


def search(next_logits,grammar,*,width,groups,penalty,horizon,length_penalty=0.,memoize=True):
    if width<1 or groups<1 or width%groups or penalty<0 or horizon<1 or length_penalty<0:
        raise ValueError("Invalid beam-search dimensions or penalties")
    slots=width//groups
    initial=Beam((),State(grammar))
    streams=[[initial] for _ in range(groups)]
    completed=[{} for _ in range(groups)]
    trace=[]
    mem={}
    calls=hits=0
    for step in range(horizon):
        used=Counter()
        for gi in range(groups):
            choices=[]
            for parent in streams[gi]:
                if memoize and parent.sequence in mem:
                    model=mem[parent.sequence]
                    hits+=1
                else:
                    logits=np.asarray(next_logits((BOS,*parent.sequence)),dtype=float)
                    if logits.shape!=(len(grammar.stoi),) or not np.isfinite(logits).all():
                        raise ValueError("Native logits shape or finite-value contract failed")
                    model=logits-np.logaddexp.reduce(logits)
                    calls+=1
                    if memoize:
                        mem[parent.sequence]=model
                allowed=parent.state.allowed(horizon-step,2)
                for token in sorted(grammar.stoi[word] for word in allowed):
                    raw=parent.raw+float(model[token])
                    score=parent.score+float(model[token])-penalty*used[token]
                    seq=(*parent.sequence,token)
                    choices.append((score,seq,raw,parent.state))
            chosen=sorted(choices,key=lambda x:(-x[0],x[1]))[:slots]
            streams[gi]=[]
            for score,seq,raw,state in chosen:
                # EOS stays in the bounded completion bank. It is never expanded.
                new=Beam(seq,extend(state,grammar.itos[seq[-1]]),raw,score)
                trace.append(dict(step=step,group=gi,sequence=seq,raw=raw,score=score,
                                  penalty_count=used[seq[-1]],phase=new.state.phase))
                if seq[-1]==EOS:
                    completed[gi][seq]=new
                    if len(completed[gi])>slots:
                        loser=min(completed[gi].values(),key=lambda v:(v.score/(len(v.sequence)**length_penalty),tuple(-z for z in v.sequence)))
                        del completed[gi][loser.sequence]
                else:
                    streams[gi].append(new)
            used.update(seq[-1] for _,seq,_,_ in chosen)
        if not any(streams):
            break
    # Global exact-sequence deduplication never silently refills a request.
    result={}
    for gi,bank in enumerate(completed):
        for s,b in bank.items():
            rank=b.score/(len(s)**length_penalty)
            item=dict(group=gi,ids=s,score=b.score,raw=b.raw,rank=rank)
            if s not in result or rank>result[s]["rank"]:
                result[s]=item
    ordered=sorted(result.values(),key=lambda v:(-v["rank"],v["ids"]))
    return ordered,trace,dict(model_prefix_calls=calls,model_prefix_cache_hits=hits,
                              dead_or_duplicate_slots=width-len(ordered),completed_per_group=list(map(len,completed)))


def cpu_test():
    p31=read(DATA/"graph_gate.json")
    assert "passed" in p31
    grammar=Grammar(STOI)
    def toy(x):
        stage=len(x)-1
        z=np.full(len(VOCAB),-40.)
        fav=[("Si",3.),("C",2.)] if stage==0 else (
            [("0",4.),("Si",-2.),("O",-3.)] if stage in (1,2) else (
                [("+oo",3.),("o+o",2.)] if stage==3 else [("<",4.)]))
        for w,s in fav:
            z[STOI[w]]=s
        if stage in (1,2,3):
            # Strong illegal high logits verify that diversity never changes C2.
            z[STOI["<"]]=10.
        return z
    report={}
    for groups in (1,2,4):
        args=dict(width=8,groups=groups,penalty=.5,horizon=8)
        out,trace,meta=search(toy,grammar,**args)
        other,redo,cost=search(toy,grammar,**args,memoize=False)
        assert out==other and trace==redo and meta["model_prefix_calls"]<=cost["model_prefix_calls"]
        assert out and len(out)==len({r["ids"] for r in out})
        end=set()
        for r in trace:
            path=r["sequence"]
            left=State(grammar)
            for k in path[:-1]:
                left.append(grammar.itos[k])
            assert grammar.itos[path[-1]] in left.allowed(8-r["step"],2)
            assert math.isfinite(r["score"]) and r["score"]<=r["raw"]+1e-12
            if path[-1]==EOS:
                end.add((r["group"],path))
            assert not any((r["group"],path[:i]) in end for i in range(1,len(path)))
        for r in out:
            ids=list(r["ids"])
            body,first,status=decode_completion(ids+[EOS]*(WINDOW-len(ids)))
            assert status=="OK" and body is not None and first==len(ids)-1
        if groups>1:
            assert any(r["penalty_count"] for r in trace)
        report[str(groups)]=dict(completions=len(out),expanded=len(trace),**meta)
        dump(DATA/f"standard_dbs_trace_g{groups}.json",trace)
    zero=search(toy,grammar,width=8,groups=1,penalty=0,horizon=8)
    plain=search(toy,grammar,width=8,groups=1,penalty=2,horizon=8)
    assert zero==plain
    best,_,_=search(toy,grammar,width=1,groups=1,penalty=0,horizon=5)
    assert best and tuple(grammar.itos[x] for x in best[0]["ids"])==("Si","0","0","+oo","<")
    # Golden first-step Hamming penalty manually computed from previous groups.
    _,start,_=search(toy,grammar,width=2,groups=2,penalty=1.25,horizon=5)
    assert [grammar.itos[r["sequence"][0]] for r in start if r["step"]==0]==["Si","C"]
    parent=State(grammar)
    left,right=extend(parent,"Si"),extend(parent,"C")
    left.words.append("fault injection")
    assert parent.words==[] and right.words==["C"]
    dump(DATA/"standard_dbs_cpu.json",dict(passed=True,masks_c2=True,cached_exact=True,
         EOS_no_expand=True,unique_retention=True,manual_branch_score=True,group_independence=True,by_group=report))
    print("Standard DBS CPU contract PASS",report)


if __name__=="__main__":
    cpu_test()
