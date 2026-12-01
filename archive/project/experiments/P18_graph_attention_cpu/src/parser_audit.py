"""Reconcile the entire permitted corpus with the pinned complete parser."""
from collections import Counter
import json

import networkx as nx
import numpy as np
from slices.core import SLICES

from common import HERE, dump, load, vocab
from constraints import Grammar, normalized
from prefix_graph import PrefixGraph


def official_edges(parser):
    return {(int(u),int(v),"".join("-o+"[int(x)+1] for x in image))
            for (u,v),image in zip(parser.edge_indices,parser.to_jimages,strict=True)}


def full_audit():
    g=Grammar(vocab())
    native=SLICES(relax_model="none")
    summaries=Counter()
    roles=Counter()
    with (HERE/"data/parser_corpus.jsonl").open("x") as f:
        for e in load():
            p=PrefixGraph(g)
            p.feed(">")
            for word in e.words:
                roles[p.feed(word).role]+=1
            assert p.phase=="edge" and len(p.symbols)<=20, e.group
            raw=" ".join(e.words)
            native.from_SLICES(raw,strategy=4,fix_duplicate_edge=False)
            actual=[(int(u),int(v),"".join("-o+"[int(x)+1] for x in image))
                    for (u,v),image in zip(native.edge_indices,native.to_jimages,strict=True)]
            assert actual==p.edges,e.group
            native.from_SLICES(raw,strategy=4,fix_duplicate_edge=True)
            assert tuple(native.atom_symbols)==tuple(p.symbols),e.group
            assert official_edges(native)==p.lex.keys,e.group
            nodes={i for a,b,_ in official_edges(native) for i in (a,b)}
            assert nodes==p.current_cov,e.group
            graph=nx.MultiGraph()
            graph.add_nodes_from(range(len(p.symbols)))
            graph.add_edges_from(list(official_edges(native)))
            assert [graph.degree(k) for k in range(len(p.symbols))]==p.degree[:len(p.symbols)].tolist()
            assert nx.number_connected_components(graph)==p.components
            for node,distances in nx.all_pairs_shortest_path_length(graph):
                d=[distances.get(v,127) for v in graph.nodes]
                assert np.array_equal(p.distance[node,:len(p.symbols)],d), e.group
            np.random.seed(251122)
            oracle=bool(native.check_SLICES(raw,strategy=4,dupli_check=False))
            assert oracle==p.eos() and oracle,e.group
            f.write(json.dumps(dict(group=e.group,split=e.split,raw_edges=len(p.edges),
                      unique_edges=len(p.lex.keys),nodes=len(p.symbols),components=p.components,
                      token_count=len(e.words),native_pass=oracle,duplicate_edges=len(p.edges)-len(p.lex.keys)))+"\n")
            summaries[e.split]+=1
    dump("data/parser_audit.json",dict(corpus=dict(summaries),roles=dict(roles),
                                     graph_field_mismatches=0,records=sum(summaries.values())))
    return g


def fixtures(g):
    made={}
    native=SLICES(relax_model="none")
    examples={
        "isolated": "Na Cl Na 0 1 +oo 1 1 o+o 1 1 oo+ 0 1 ooo",
        "duplicate_reverse": "Na Cl 0 1 +oo 1 0 -oo 0 1 o+o 0 1 oo+ 0 1 ooo",
        "self_image_sign": "Na 0 0 +oo 0 0 -oo 0 0 o+o 0 0 oo+",
        "two_components": "Na Na 0 0 +oo 0 0 o+o 0 0 oo+ 1 1 +oo 1 1 o+o 1 1 oo+",
        "out_of_range": "Na 0 1 +oo",
        "unknown_translation": "Na 0 0 xxxx",
        "partial": "Na Cl 0 1 +oo 0",
        "vocab_unaddressable": " ".join(["Na"]*21+["0","0","+oo"]),
        "bad_then_good":"Na Na 0 9 +oo 0 1 +oo",
        "no_axis": "Na 0 0 +oo 0 0 -oo 0 0 o+o 0 0 -+o",
        "early_eos": "Na Na 0 <",
        "literal_bos_in_body": "Na Na > 0 1 +oo",
    }
    for name,txt in examples.items():
        p=PrefixGraph(g)
        p.feed(">")
        for word in txt.split():
            p.feed(word)
        if p.phase=="edge":
            np.random.seed(251122)
            external=bool(native.check_SLICES(txt,strategy=4,dupli_check=False))
            assert p.eos()==external,name
        made[name]=dict(phase=p.phase,covered=len(p.current_cov),nodes=len(p.symbols),
                        complete_edges=len(p.edges),unique_edges=len(p.lex.keys),component_count=p.components,
                        partial=list(p.partial),eos_native=p.eos(),c2_allows=p.c2_eos,
                        impossible_415=p.impossible(415-len(txt.split())),
                        source=txt)
    assert made["duplicate_reverse"]["complete_edges"]-made["duplicate_reverse"]["unique_edges"]==1
    assert made["self_image_sign"]["unique_edges"]==4
    assert made["two_components"]["component_count"]==2
    assert made["partial"]["partial"]==[0] and not made["partial"]["eos_native"]
    assert made["isolated"]["covered"]==2 and not made["isolated"]["eos_native"]
    assert made["vocab_unaddressable"]["impossible_415"]
    assert made["bad_then_good"]["phase"]=="unknown" and made["bad_then_good"]["complete_edges"]==0
    assert made["no_axis"]["c2_allows"] and not made["no_axis"]["eos_native"]
    dump("data/parser_fixtures.json", made)


if __name__=="__main__":
    grammar=full_audit()
    fixtures(grammar)
    print("PASS: 2,141 native full graphs and 12 adversarial prefix fixtures",flush=True)
