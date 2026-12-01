"""Paired suffix perturbations for P19 sets across the development groups."""
import numpy as np

from p19_common import WINDOW,codebook,dump,load_split
from constraints import Grammar
from prefix_graph import PrefixGraph
from legal_sets import legal_endpoints


def scan(g,words):
    p=PrefixGraph(g,distances=False)
    p.feed(">")
    snapshots=[]
    for t,word in enumerate(words):
        snapshots.append((p.phase,p.partial,legal_endpoints(p,WINDOW-t)))
        p.feed(word)
    return snapshots


if __name__=="__main__":
    vocab=codebook()
    grammar=Grammar(vocab)
    all_groups=load_split()
    ids=sorted(all_groups)
    rng=np.random.default_rng(191945)
    receipts=[]
    for i in rng.choice(len(ids),size=160,replace=False):
        group=ids[int(i)]
        words=all_groups[group]["words"]
        t=int(rng.integers(1,len(words)-1))
        modified=words[:t]+[grammar.itos[int(j)] for j in rng.integers(0,len(vocab),len(words)-t)]
        observed=scan(grammar,words)
        alternative=scan(grammar,modified)
        shortened=scan(grammar,words[:t+1])
        assert observed[:t+1]==alternative[:t+1]==shortened
        receipts.append(dict(group=group,observed=t,prefix_rows=t+1,changed=0))
    dump("data/set_causality.json",dict(groups=160,violations=0,rows=sum(r["prefix_rows"] for r in receipts),receipts=receipts))
    print("PASS: 160 prefix/alternate-suffix mask checks",flush=True)
