"""Verify all known history and fresh prefixes without a model call."""
from benchmark import p16
from semantic_prefix_aligner import scan
from io110 import *

def main():
    lock=read(M/"plan.json")
    vocab=read(lock["source_vocabulary"])
    g=p16.p15.Grammar(vocab)
    eos=g.stoi["<"]
    counts={}
    for label in ("history_pilot","fresh_pilot","history_test","fresh_test"):
        n=0
        items=read(M/f"non_eos_{label}.json")
        for r in items:
            result=[]
            p=r["position"]
            for k in ("A","B"):
                nxt=r[f"{k}_next"]
                assert nxt!=eos and len(r[k])==p
                x=list(scan(g,r[k]+[nxt]))
                assert len(x)==p+1 and nxt in x[-1].legal
                result.append(x[-1])
            assert result[0].graph_key()==result[1].graph_key()
            assert result[0].legal==result[1].legal==tuple(r["legal"])
            n+=1
        counts[label]=n
    save(M/"non_eos_full_prompt_contract.json",dict(status="PASS",counts=counts,
             method="Every prior token checked with frozen C2 remaining budget; current semantic state and legal set identical"))

if __name__=="__main__":main()
