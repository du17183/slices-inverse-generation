"""Replay the frozen C2 probability conventions on already captured smoke logits."""
import numpy as np
import torch

from common101 import *
from constraints import Grammar,State
from data45 import STOI
from generate import p15
from mask30 import Masks,Prefix
from policies import allowed


def main():
    torch.set_num_threads(1)
    g=Grammar(STOI)
    mask=Masks(g)
    receipt=[]
    for case,c in read(M/"cases.json").items():
        source=paths("smoke",case)/"model.json"
        doc=read(source)
        for trace in doc["checks"]["full_reference_trace"]:
            state=Prefix(g)
            ref=State(g)
            for word in trace["prefix"]:
                state.append(word)
                ref.append(word)
            horizon=415-trace["position"]
            active=set(mask.allowed_ids(state,horizon))
            slow=allowed(ref,horizon,"C2")
            assert active=={g.stoi[w] for w in slow}
            assert state.n==trace["visible_nodes"]
            slots=[i for i,p in enumerate(trace["pointer_logp"]) if p is not None]
            assert slots==list(range(state.n))
            logits=torch.tensor(trace["fused_logits"],dtype=torch.float32)[None]/.9
            legal=torch.tensor([j in active for j in range(len(STOI))],dtype=torch.bool)
            z=logits.masked_fill(~legal,-torch.inf)
            filtered=p15.filtered(z,50,.9)
            soft=torch.softmax(filtered,-1)[0]
            assert abs(float(soft.sum())-1.)<1e-7 and (soft[~legal]==0).all()
            assert bool(torch.isfinite(soft).all())
            result=trace|dict(case=case,source_sha256=sha(source),fixture_only=True,
               c2_legal_ids=sorted(active),c2_legal_words=[g.itos[k] for k in sorted(active)],
               nucleus_probabilities={str(j):float(soft[j]) for j in range(len(STOI)) if soft[j]>0},
               probability_sum=float(soft.sum()))
            receipt.append(result)
    assert len(receipt)==len(SEEDS)*3
    dump(M/"smoke_probability_trace.json",receipt)
    print("C2 probability replay PASS",len(receipt))


if __name__=="__main__":
    main()
