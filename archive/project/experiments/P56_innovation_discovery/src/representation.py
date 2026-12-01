"""Read P53/P54 historical graph rows, then test a rooted observable-region contract."""
from collections import Counter, defaultdict
import gzip
from itertools import islice
import json
from pathlib import Path

import networkx as nx
import numpy as np

from graph53 import Graph,bag,canonical_chart,chart_transform,digraph,normalize,reverse,transport

HERE=Path(__file__).resolve().parents[1]
P53=HERE.parent/"P53_periodic_graph_relation_prediction/data"
P54=HERE.parent/"P54_incremental_periodic_relation/data"
STAGES=(4,6,8,10)

def read(p):
    with gzip.open(p,"rt") as f:
        yield from map(json.loads,f)

def region(p):
    edges=tuple(map(tuple,p["committed"]))
    root=tuple(sorted(edges[-1][:2]))
    nodes=set(root)
    for e in edges:
        if any(i in root for i in e[:2]): nodes.update(e[:2])
    visible=tuple(e for e in edges if e[0] in nodes and e[1] in nodes)
    return root,tuple(sorted(nodes)),visible

def rooted_graph(p,L):
    root,nodes,edges=L
    idx={u:i for i,u in enumerate(nodes)}
    els=tuple(p["symbols"][i]+("|root" if i in root else "|other") for i in nodes)
    return Graph(els,transport(edges,idx))

def mapped_view(a,b,m):
    root,vs,es=b
    return tuple(sorted(m[x] for x in root)),tuple(sorted(m[x] for x in vs)),transport(es,m)

def descriptor(p,L):
    root,nodes,es=L
    sy=p["symbols"]
    d=Counter(v for e in es for v in e[:2])
    form=tuple(sorted(Counter(sy).items()))
    cnt=Counter((min(sy[u],sy[v]),max(sy[u],sy[v])) for u,v,*_ in es)
    edge_shift=Counter((min(sy[u],sy[v]),max(sy[u],sy[v]),tuple(sorted(map(abs,n)))) for u,v,*n in es)
    return dict(form=form,root=tuple(sorted(sy[x] for x in root)),degree=tuple(sorted(d[x] for x in root)),
                summary=(len(nodes),len(es),tuple(sorted(d.values())),tuple(sorted(cnt.items()))),
                shift=tuple(sorted(edge_shift.items())))

def evidence():
    witness={}; cr={}
    for x in read(P53/"graphs_and_witnesses.jsonl.gz"):
        if x["status"]=="CANONICAL_PROBE":cr[x["group"]]=x
        if x["status"]=="UNIQUE":witness[x["group"],x["view"]]=x["alt_to_canonical"]
    original={}; archive={}; counts=defaultdict(Counter); dims=defaultdict(Counter)
    pairs=defaultdict(list); eligible=Counter();uids=defaultdict(set)
    path=HERE/"structured_representation/matched_observations.jsonl.gz"
    with gzip.open(path,"wt",compresslevel=2) as out:
        for p in read(P54/"prefix_states.jsonl.gz"):
            g,k=p["group"],p["event"]
            q=region(p)
            if p["kind"]=="CANONICAL_PROBE":
                original[g,k]=(p,q,descriptor(p,q))
                continue
            a,L,d=original[g,k]
            x=mapped_view(L,q,witness[g,p["view"]])
            common=(L[:2]==x[:2])
            topo=common and Counter(tuple(sorted(e[:2])) for e in L[2])==Counter(tuple(sorted(e[:2])) for e in x[2])
            typed=topo and bag(L[2])==bag(x[2])
            kind=p["split"],k
            f=counts[kind]
            f.update(["available"])
            form=len(set(p["symbols"]))
            for fkey in (cr[g]["material_system"],f"composition_species:{form}"):
                dims[kind,fkey].update(["available"]+["matched"]*typed)
            if common: f.update(["same_visible_nodes_and_roots"])
            if topo:f.update(["same_topology"])
            if not typed:
                out.write(json.dumps([p["key"],False,common,topo])+"\n")
                continue
            f.update(["same_typed_region"])
            uids[kind].add(g)
            archive[g,k]=True
            graph1,graph2=rooted_graph(a,L),rooted_graph(p,q)
            match=nx.algorithms.isomorphism.DiGraphMatcher(digraph(graph1),digraph(graph2),
                node_match=lambda a,b:a["element"]==b["element"],edge_match=lambda a,b:a["voltages"]==b["voltages"])
            m=list(islice(match.isomorphisms_iter(),2))
            assert m
            locally_unique=len(m)==1
            f["unique_local_map"]+=locally_unique
            f["unambiguous_edge_slots"]+=locally_unique and len(set(map(normalize,L[2])))==len(L[2])
            pairs[kind].append((g,L,d))
            out.write(json.dumps([p["key"],True,locally_unique,list(q[0]),list(q[1])])+"\n")
    return counts,dims,pairs,original,uids

def negatives(pairs,original):
    """Conservative identity probe. A hard negative can truly share observable structure."""
    neg={}
    for (split,k),pos in pairs.items():
        donor=defaultdict(list)
        for (name,j),(row,reg,t) in original.items():
            if j==k and row["split"]==split:
                donor[t["form"],t["root"],t["degree"]].append((name,t))
        rows=[]
        for g,L,d in pos:
            cand=sorted((gid,z) for gid,z in donor[d["form"],d["root"],d["degree"]] if gid!=g)
            if cand:
                gid,z=cand[0]  # fixed stable tie, no endpoint or future scoring
                rows.append(dict(group=g,other=gid,topological_same=d["summary"]==z["summary"],chart_screen_same=d["shift"]==z["shift"]))
        neg[split,k]=rows
    return neg

def transform_tests(original):
    rng=np.random.default_rng(560042)
    count=0
    for (gid,k),(p,L,t) in original.items():
        if k!=8 or p["split"]!="val":continue
        g=rooted_graph(p,L)
        order=rng.permutation(len(g.edges));orient=rng.integers(0,2,size=len(order))
        perm=rng.permutation(len(g.elements))
        u=np.array(((1,1,0),(0,1,0),(0,0,1)),dtype=int)
        h,_=chart_transform(g,perm,u,rng.integers(-1,2,size=(len(perm),3)),order,orient)
        slots=[None]*len(order)
        pinv=np.argsort(perm)
        for edge,i,flip in zip(h.edges,order,orient,strict=True):
            z=reverse(edge) if flip else edge
            slots[i]=(pinv[z[0]],pinv[z[1]],*z[2:])
        assert canonical_chart(g)==canonical_chart(Graph(g.elements,tuple(slots)))
        count+=1
        if count==64:break
    return count

def main():
    obs,dims,pairs,original,groups=evidence()
    neg=negatives(pairs,original)
    a={}
    for (s,k),c in obs.items():
        cc=dict(c,independent_crystals=len(groups[s,k]))
        negs=neg.get((s,k),[])
        cc.update(matched_composition_negatives=len(negs),negative_crystals=len({r["group"] for r in negs}),
                  negative_donor_crystals=len({r["other"] for r in negs}),
                  negatives_same_topology_screen=sum(r["topological_same"] for r in negs),
                  negatives_same_chart_screen=sum(r["chart_screen_same"] for r in negs))
        a[f"{s}:{k}"]=cc
    result=dict(by_split_stage=a,by_system_and_composition={f"{s}:{k}:{x}":dict(n) for ((s,k),x),n in dims.items()},
       transformed_regions=transform_tests(original),negative_definition="matched composition and rooted degrees; no model fit if support below locked gate")
    (HERE/"structured_representation/cpu.json").write_text(json.dumps(result,indent=2)+"\n")
    print(a,flush=True)

if __name__=="__main__":main()
