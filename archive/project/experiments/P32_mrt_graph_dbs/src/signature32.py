"""Causal structure summaries from the pinned P18 prefix parser."""
from collections import Counter
import numpy as np
from prefix_graph import PrefixGraph
from constraints import LABELS

LABEL_CATEGORIES=tuple(sorted(set(min(a,a.translate(str.maketrans("+-","-+"))) for a in LABELS)))
PHASES=("atoms","second","image","edge","ended")
FIELDS=("degree_hist_0..8plus","periodic_label_hist_signless","components_per_node",
        "largest_component_fraction","degree_pair_00..33","coverage","completed_edges_squashed",
        "loop_fraction","hetero_edge_fraction","pending_uncovered","phase","can_end")


def signature(parser):
    if parser.phase not in PHASES or parser.unaddressable or not parser.edges or not len(parser.symbols):
        return None
    n=len(parser.symbols)
    stats=np.bincount(np.minimum(parser.degree[:n],8),minlength=9)/n
    # Use properly committed edges. Neither planned nor partial image labels enter.
    es=tuple(parser.lex.keys)
    hist=Counter(min(word,word.translate(str.maketrans("+-","-+"))) for _,_,word in es)
    period=[hist[w]/len(es) for w in LABEL_CATEGORIES]
    degree_pairs=np.zeros((4,4))
    for u,v,_ in es:
        a,b=sorted((min(3,int(parser.degree[u])),min(3,int(parser.degree[v]))))
        degree_pairs[a,b]+=1/len(es)
    part=parser.partial
    comp_sizes=Counter(parser.root(i) for i in range(n))
    feature=np.array([*stats,*period,*degree_pairs.flatten(),
        len(comp_sizes)/n,max(comp_sizes.values())/n,len(parser.current_cov)/n,
        len(es)/(n+len(es)),sum(u==v for u,v,_ in es)/len(es),
        sum(parser.symbols[u]!=parser.symbols[v] for u,v,_ in es)/len(es),
        sum(x not in parser.current_cov for x in set(part))/2,
        *(int(parser.phase==p) for p in PHASES),float(parser.c2_eos)],dtype=float)
    return feature

def capture(grammar,words,positions):
    p=PrefixGraph(grammar,distances=False)
    data={}
    for j,w in enumerate(words,1):
        p.feed(w)
        if j in positions:
            counts=Counter(p.symbols)
            f=signature(p)
            data[j]=dict(signature=None if f is None else f.tolist(),
                         n=len(p.symbols),edges=len(p.lex.keys),phase=p.phase,composition=dict(counts))
    return data
