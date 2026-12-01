"""Create purely prefix-observable candidate features, and isolated offline controls."""
from collections import Counter
from itertools import combinations_with_replacement
import networkx as nx
import numpy as np

from graph53 import bag, basis_rank, forest_cycles

def graph_summary(p):
    n=len(p["symbols"])
    edges=p["committed"]
    g=nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from(e[:2] for e in edges)
    degrees=Counter(v for e in edges for v in e[:2])
    counts=Counter(tuple(sorted(e[:2])) for e in edges)
    by_pair={}
    for x,m in bag(edges).items():
        by_pair.setdefault(x[:2],[]).extend([np.array(x[2:],dtype=np.int64)]*m)
    shortest=dict(nx.all_pairs_shortest_path_length(g))
    components=[len(c) for c in nx.connected_components(g)]
    rank=basis_rank(forest_cycles(n,edges))
    prefix=dict(components=len(components),max_component=max(components),cycles=len(edges)-n+len(components),
       gauge_cycle_rank=rank,loops=sum(e[0]==e[1] for e in edges),parallel=sum(v>1 for v in counts.values()),
       degree_mean=2*len(edges)/n,degree_max=max(degrees.values(),default=0),uncovered=n-len(p["coverage"]))
    return g,degrees,counts,by_pair,shortest,prefix

def candidate_features(p,conditions):
    """No full graph, spacing, final lengths or witness mappings enter this function."""
    els=p["symbols"]
    n=len(els); e=len(p["committed"]); t=p["index"]
    comp={f"ratio:{k}":v/n for k,v in sorted(Counter(els).items())}
    composed=dict(comp,system=conditions["material_system"],eform=conditions["eform"])
    base=dict(composed,n=n,k=e,observed_length=t,coverage=len(p["coverage"]))
    g,deg,edges,by_pair,dist,summary=graph_summary(p)
    raw_axes=[sum(abs(a[i+2]) for a in p["committed"]) for i in range(3)]
    for u,v in combinations_with_replacement(range(n),2):
        typ="|".join(sorted([els[u],els[v]]))
        x={"pair_species":typ,"loop_candidate":int(u==v)}
        simple=dict(base,**x)
        d0,d1=sorted([deg[u],deg[v]])
        seen=edges[u,v]
        axis={f"raw_axis:{i}":w for i,w in enumerate(raw_axes)}
        pair_axis=[sum(abs(a[i]) for a in by_pair.get((u,v),[])) for i in range(3)]
        raw_pair={f"pair_axis:{i}":float(w) for i,w in enumerate(pair_axis)}
        gfeat=dict(summary,degree_min=d0,degree_max_pair=d1,seen_parallel=seen,
            path=dist[u].get(v,n+1),common_neighbor=len(set(g[u])&set(g[v])),
            triangle_paths=sum(g.has_edge(a,b) for a in g[u] for b in g[v] if a!=b))
        ge=by_pair.get((u,v),[])
        # Voltage difference for parallel nonloop arcs survives switching and GL(3,Z).
        steps=[(b-a) for i,a in enumerate(ge) for b in ge[i+1:]]
        # For a loop, use the span of the individual winding vectors. Reversals may independently flip loops.
        winding=(ge if u==v else steps)
        gfeat.update(pair_winding_rank=basis_rank(winding),
           pair_gcd_max=max((int(np.gcd.reduce(np.abs(s))) for s in winding),default=0))
        yield u,v,dict(Composition=dict(composed,**x),Count=simple,Graph=dict(simple,**gfeat,**axis,**raw_pair),
                        B3=dict(simple,**gfeat))
