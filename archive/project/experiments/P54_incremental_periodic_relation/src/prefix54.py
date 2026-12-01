"""Build prefix-only state, label archives, and offline equivalence witnesses."""
from collections import Counter, defaultdict
from itertools import combinations_with_replacement, islice, product
import json
from pathlib import Path

import networkx as nx
import numpy as np

from common53 import DATA, dump, readlines, table, writer
from graph53 import Graph, bag, canonical_chart, digraph, normalize, transport
from prefix53 import Reader, grammar, prefix_state

HOME54=Path(__file__).resolve().parents[1]
OUT=HOME54/"data"
STAGES=(4,6,8,10)
ALIGN=(2,4,6,8,10,16)
IMAGES=tuple(product((-1,0,1),repeat=3))
LOOP_IMAGES=tuple(x for x in IMAGES if x<(0,0,0))

def candidates(symbols):
    for u,v in combinations_with_replacement(range(len(symbols)),2):
        yield u,v,(LOOP_IMAGES if u==v else IMAGES)

def get_states(g,body,edges):
    reader=Reader(g)
    words=body.split()
    result={}
    for word in words:
        role=reader.feed(word)
        if role.role=="invalid":
            raise ValueError((word,reader.graph.phase))
        if role.role=="PeriodicEdgeLabel" and len(reader.graph.edges) in ALIGN:
            assert tuple(reader.graph.edges[-1][:2])==tuple(edges[len(reader.graph.edges)-1][:2])
            result[len(reader.graph.edges)]=reader.snapshot()
    assert reader.snapshot()["committed"]==tuple(map(tuple,edges))
    return words,result

def record(target):
    return sorted((edge,n) for edge,n in target.items())

def perturb(g,words,p,rng):
    # Each intervention leaves the selected, explicitly sliced input fixed.
    n=p["index"]
    left,tail=words[:n],words[n:]
    shuffled=list(tail)
    rng.shuffle(shuffled)
    variants={
        "replacement":left+["0","0","+oo"]+tail[3:],
        "truncation":left,
        "randomization":left+shuffled,
        "partial_edge":left+["0","0"]+tail,
        "eos":left+["<"]+tail,
        "padding":left+tail+["<","<","<"],
    }
    for full in variants.values():
        assert prefix_state(g,full[:n])==p
    # The already-observed first or second endpoint is allowed to change the current
    # parser state. Vary only bytes after that partial observation.
    for cut,phase in ((1,"second"),(2,"image")):
        if len(tail)>=3:
            partial=left+tail[:cut]
            q=prefix_state(g,partial)
            assert q["phase"]==phase and q["committed"]==p["committed"] and len(q["partial"])==cut
            corrupted=partial+["<","0","+oo","<"]
            assert prefix_state(g,corrupted[:n+cut])==q
            variants["partial_observed_"+phase]=corrupted
    return variants.keys()

def topology_network(elements,edges):
    g=nx.Graph()
    g.add_nodes_from((i,{"element":x}) for i,x in enumerate(elements))
    for (u,v),m in Counter(tuple(sorted(x[:2])) for x in edges).items():
        g.add_edge(u,v,m=m)
    return g

def topology_prefilter(elements,edges):
    g=topology_network(elements,edges)
    return g,Counter((elements[i],g.degree(i,weight="m"),g.has_edge(i,i)) for i in g)

def same_topology(left,right):
    a,x=topology_prefilter(left.elements,left.edges)
    b,y=topology_prefilter(right.elements,right.edges)
    return x==y and nx.is_isomorphic(a,b,node_match=lambda a,b:a["element"]==b["element"],
                                      edge_match=lambda a,b:a["m"]==b["m"])

def same_chart_matches(left,right):
    m=nx.algorithms.isomorphism.DiGraphMatcher(digraph(left),digraph(right),
        node_match=lambda a,b:a["element"]==b["element"],edge_match=lambda a,b:a["voltages"]==b["voltages"])
    return list(islice(m.isomorphisms_iter(),9))

def alignment(q,p,ref_edges,full,row,k):
    mapping=row["alt_to_canonical"]
    x=Graph(tuple(q["symbols"]),tuple(q["committed"]))
    z=Graph(tuple(p["symbols"]),tuple(p["committed"]))
    a,b=bag(x.edges),bag(transport(z.edges,mapping))
    assert Counter(x.elements)==Counter(z.elements)
    pairs=lambda edges:Counter(tuple(sorted(e[:2])) for e in edges)
    prefix_slots=sorted(a.elements()),sorted(b.elements())
    same_nodes=all(x.elements[mapping[i]]==el for i,el in enumerate(z.elements))
    same_cover=set(q["coverage"])=={mapping[i] for i in p["coverage"]}
    exact=same_nodes and same_cover and a==b
    fixed_topology=same_nodes and same_cover and pairs(prefix_slots[0])==pairs(prefix_slots[1])
    topo=fixed_topology or same_topology(x,z)
    chart=exact
    if fixed_topology and not exact:
        # Explicit bijection of sorted slots with identical endpoints. A positive
        # normal-form match certifies these slots, but a negative is not exhaustive
        # over parallel-edge permutations or loop orientations.
        left=Graph(x.elements,tuple(prefix_slots[0]))
        right=Graph(x.elements,tuple(prefix_slots[1]))
        chart=canonical_chart(left)==canonical_chart(right)
    maps=same_chart_matches(z,x) if topo else []
    target_a=bag(ref_edges)-a
    target_b=bag(full)-bag(z.edges)
    labels=[target_a==bag(transport(tuple(target_b.elements()),m)) for m in maps]
    if exact:
        assert target_a==bag(transport(tuple(target_b.elements()),mapping))
        assert maps
    return dict(group=row["group"],split=row["split"],view=row["view"],event=k,
        token_exact=q["tokens"]==p["tokens"],token_length_equal=q["index"]==p["index"],
        same_completed_count=True,declared_count_equal=len(x.elements)==len(z.elements),
        covered_count_equal=len(q["coverage"])==len(p["coverage"]),mapped_cover_equal=same_cover,
        nonzero_count_equal=sum(v for e,v in a.items() if any(e[2:]))==sum(v for e,v in b.items() if any(e[2:])),
        partial_edge_either=bool(q["partial"] or p["partial"]),unlabeled_voltage_topology=topo,
        mapped_topology=fixed_topology,p53_relation_exact=exact,fixed_slot_chart_certificate=chart,
        prefix_same_chart=bool(maps),map_count_cap9=len(maps),target_equal_some=any(labels),
        target_equal_all_checked=bool(labels) and all(labels),target_disagreement_checked=any(labels) and not all(labels),
        first_prefix_map=tuple(maps[0][i] for i in range(len(z.elements))) if maps else None,
        ref_relations=record(a),mapped_relations=record(b))

def main():
    assert (OUT/"p53_reproduction.json").exists()
    g=grammar()
    stats=Counter(); effects=Counter()
    coverage=[]; graph_groups={}; per_group=Counter()
    rng=np.random.default_rng(540042)
    with writer(OUT/"prefix_states.jsonl.gz") as pf,writer(OUT/"future_targets.jsonl.gz") as tf,writer(OUT/"alignment_rows.jsonl.gz") as af:
        for row in readlines(DATA/"graphs_and_witnesses.jsonl.gz"):
            status=row["status"]
            if status not in ("CANONICAL_PROBE","UNIQUE"): continue
            key=row["group"]
            words,prefix=get_states(g,row["body"],row["edges"])
            if status=="CANONICAL_PROBE":
                graph_groups[key]=(row,prefix)
            else:
                per_group[key]+=1
            stats[f"{row['split']}.{status}.views"]+=1
            full=bag(row["edges"])
            for k in STAGES:
                active=k in prefix
                coverage.append(dict(group=key,view=row["view"],split=row["split"],kind=status,
                                     event=k,available=active,full_edge_count=len(row["edges"])))
                if not active: continue
                p=prefix[k]
                in_key=f"{key}:{row['view']}:{k}"
                # Only properties that are provided as generation conditions alongside
                # the token prefix, not any completed graph or alignment mapping.
                ref=graph_groups[key][0]
                visible=p["symbols"]
                c=set(range(len(visible)))
                committed=bag(p["committed"])
                unseen=full-committed
                assert not committed-full
                known=Counter({e:x for e,x in unseen.items() if e[0] in c and e[1] in c})
                missing=unseen-known
                bad=[e for e in known if e[2:] not in (LOOP_IMAGES if e[0]==e[1] else IMAGES)]
                assert not bad, (key,k,bad)
                assert not p["partial"]
                base=dict(key=in_key,group=key,view=row["view"],split=row["split"],kind=status,event=k,
                          condition=dict(system=ref["material_system"],eform=ref["eform"]),**p)
                label=dict(key=in_key,remaining=record(known),undeclared=record(missing),
                           final_edges=len(row["edges"]),full_tokens=len(words),
                           multiplicity_total=known.total(),
                           pending_existing_key= sum(v for e,v in known.items() if committed[e]),
                           repeated_beyond_binary=sum(v-1 for v in known.values()))
                pf.write(json.dumps(base)+"\n")
                tf.write(json.dumps(label)+"\n")
                for name in perturb(g,words,p,rng):
                    effects[name]+=1
                stats[f"{row['split']}.{status}.event{k}"]+=1
            if status=="UNIQUE":
                ref,p0=graph_groups[key]
                for k in sorted(set(prefix)&set(p0)):
                    a=alignment(p0[k],prefix[k],ref["edges"],row["edges"],row,k)
                    af.write(json.dumps(a)+"\n")
                    stats[f"align.event{k}"]+=1
            if len(graph_groups)%500==0 and status=="CANONICAL_PROBE":
                print("groups",len(graph_groups),flush=True)
    table(OUT/"stage_manifest.csv",coverage)
    table(OUT/"views_per_crystal.csv",[dict(group=g,split=row["split"],certified_views=per_group[g])
                                      for g,(row,_) in graph_groups.items()])
    dump(OUT/"causality.json",dict(interventions=dict(effects),checks=sum(effects.values()),mismatches=0,
         coverage=dict(stats),note="Cut at observation index; test causal extraction and partial-edge state. No model forward."))
    print("causality",effects,flush=True)

if __name__=="__main__":
    main()
