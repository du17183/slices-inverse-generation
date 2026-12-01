"""Independently enumerate every matching ordered token path in a small alphabet."""
from collections import Counter
from functools import lru_cache
from itertools import product
import json
import time

from inputs import GRAMMAR,ROOT,write_csv,write_json
from prefix_parser import Parser,Terminator
from safe_pruning import ARMS,rejects_candidate

labels={"ooo":(0,0,0),"+oo":(1,0,0),"o+o":(0,1,0),"oo+":(0,0,1)}
t=Terminator()
start=time.monotonic()


def physical(a,b,word):
    d=labels[word]
    return min((a,b,d),(b,a,tuple(-x for x in d)))


@lru_cache(maxsize=None)
def oracle_terminal(atoms,edges):
    # Rebuild graph from independently enumerated absolute endpoints.
    covered={x for a,b,_ in edges for x in (a,b)}
    if not edges or len(covered)!=atoms:
        return False
    words=["Si"]*atoms+[part for a,b,l in edges for part in (str(a),str(b),l)]
    return t.native(" ".join(words))


def enumerate_horizon(horizon):
    # Independent exhaustive path tree. All token prefixes from the reduced
    # grammar, including dead partial records, are added before native EOS.
    prefixes={()}
    true=set()
    for atoms in (1,2):
        root=("Si",)*atoms
        prefixes.add(root)
        candidates=list(product(range(atoms),range(atoms),labels))
        stack=[(root,(),set())]
        while stack:
            p,edges,seen=stack.pop()
            if oracle_terminal(atoms,edges):
                endpoint=p if len(p)==horizon else p+("<",)
                if len(endpoint)<=horizon:
                    prefixes.add(endpoint)
                    for k in range(len(endpoint)+1):
                        true.add(endpoint[:k])
            if len(p)==horizon:
                continue
            for a,b,l in candidates:
                key=physical(a,b,l)
                v=p+(str(a),str(b),l)
                for k in range(1,min(3,horizon-len(p))+1):
                    prefixes.add(v[:len(p)+k])
                if len(v)<=horizon and key not in seen:
                    stack.append((v,edges+((a,b,l),),seen|{key}))
    return prefixes,true


def state_rows(horizon,domain,possible):
    counters=Counter()
    receipts=[]
    for path in sorted(domain,key=lambda p:(len(p),p)):
        parser=Parser(GRAMMAR,t,horizon)
        first_reject={}
        grammar_block=False
        for i,word in enumerate(path):
            if word != "<" and word not in parser.content_candidates():
                grammar_block=True
                break
            if word!="<":
                for arm in ARMS:
                    if arm not in first_reject:
                        gate=rejects_candidate(parser,word,arm)
                        if gate:
                            first_reject[arm]=(i,gate)
            parser.append(word,known_legal=True)
        # Measure incremental certificates only on paths admitted by common
        # prefix grammar. Shared grammar failures are counted separately.
        good=path in possible
        m1,rapg = "A1" in first_reject, "A2" in first_reject
        row=dict(horizon=horizon,remaining=horizon-len(path),prefix=" ".join(path),
                 oracle_reachable=good,shared_grammar_block=grammar_block,
                 M1_pruned=m1,RAPG_pruned=rapg,RAPG_reason=json.dumps(first_reject.get("A2")),
                 false_prune_RAPG=good and rapg,false_prune_M1=good and m1)
        receipts.append(row)
        counters["states"]+=1
        counters["oracle_reachable"]+=good
        counters["grammar_already_blocks"]+=grammar_block
        counters["false_prune_shared_grammar"]+=good and grammar_block
        for arm in ARMS:
            counters[f"{arm}_prune"]+=arm in first_reject and not grammar_block
            counters[f"{arm}_false"]+=arm in first_reject and good
        if not grammar_block:
            counters["RAPG_true_prune"]+=rapg and not good
            counters["M1_not_pruned"]+=not m1
            counters["RAPG_only"]+=rapg and not m1
            counters["M1_only"]+=m1 and not rapg
            counters["both"]+=m1 and rapg
            counters["neither_unreachable_in_restricted_domain"]+=not (m1 or rapg or good)
    return receipts,counters


all_rows=[]
counts=Counter()
for n in (10,11,12):
    used,reachable=enumerate_horizon(n)
    a,b=state_rows(n,used,reachable)
    counts.update(b)
    all_rows.extend(a)
    print(n,dict(b),flush=True)
write_csv(ROOT/"exhaustive/exhaustive_results.csv",all_rows)
write_json(ROOT/"exhaustive/state_space_manifest.json",
           {"horizons":[10,11,12],"n_atoms":[1,2],"atom_type":"Si","header":"empty",
            "voltage_tokens":list(labels),"native_endpoint":"official strict + B1–B3",
            "pruning_grammar":"full v4.0.2 183 tokens, more permissive than enumeration",
            "oracle_cache_count":oracle_terminal.cache_info().currsize,
            "elapsed_s":time.monotonic()-start,"counts":dict(counts)})
assert counts["A2_false"]==counts["A1_false"]==counts["false_prune_shared_grammar"]==0
