"""Features and candidate image descriptors obtained solely from observed state."""
from collections import Counter, defaultdict
from itertools import combinations
import networkx as nx
import numpy as np

from graph53 import bag, basis_rank, forest_cycles
from prefix54 import IMAGES, candidates

DIRECTIONS=np.asarray(IMAGES,dtype=np.int64)
IMAGE_INDEX={tuple(a):int(i) for i,a in enumerate(IMAGES)}
VALID_LOOP=np.array([x<(0,0,0) for x in IMAGES])

def features(state):
    symbols=state["symbols"]
    n=len(symbols)
    committed=state["committed"]
    k=len(committed)
    element_count=Counter(symbols)
    scope={"b2.n":n,"b2.k":k,"b2.length":state["index"],"b2.form":state["condition"]["eform"],
           "b2.system":state["condition"]["system"],"b2.species_n":len(element_count)}
    scope.update({f"b2.el.{el}":freq/n for el,freq in element_count.items()})
    by_pair=defaultdict(list)
    for key,m in bag(committed).items():
        by_pair[key[:2]].extend([np.asarray(key[2:])]*m)
    graph=nx.Graph()
    graph.add_nodes_from(range(n))
    graph.add_edges_from(by_pair)
    degrees=Counter(v for e in committed for v in e[:2])
    histogram=Counter(degrees[u] for u in range(n))
    scope.update({"b3.degmax":max(degrees.values(),default=0),"b3.covered":len(state["coverage"])})
    scope.update({f"b3.degree.{i}":j/n for i,j in histogram.items()})
    component_index={}; component_size={}
    for i,component in enumerate(nx.connected_components(graph)):
        for u in component:
            component_index[u]=i
            component_size[u]=len(component)
    scope.update({"b4.components":len(set(component_index.values())),
                  "b4.cycle_count":k-n+len(set(component_index.values())),
                  "b4.max_component":max(component_size.values()),
                  "b4.loops":sum(len(a) for (u,v),a in by_pair.items() if u==v),
                  "b4.parallel":sum(len(a)>1 for a in by_pair.values())})
    scope["b5.cycle_rank"]=basis_rank(forest_cycles(n,committed))
    dist=dict(nx.all_pairs_shortest_path_length(graph))
    bridges={frozenset(edge) for edge in nx.bridges(graph)}
    neighbor={u:set(graph[u])-{u} for u in graph}
    neighbor_mean={u:sum(degrees[v] for v in a)/max(1,len(a)) for u,a in neighbor.items()}
    for u,v,_ in candidates(symbols):
        label="|".join(sorted((symbols[u],symbols[v])))
        d0,d1=sorted((degrees[u],degrees[v]))
        a,b=neighbor[u],neighbor[v]
        stored=by_pair.get((u,v),[])
        winding=stored if u==v else [other-first for first,other in combinations(stored,2)]
        neigh_mean=sorted((neighbor_mean[u],neighbor_mean[v]))
        desc=dict(scope,**{
            "b2.pair":label,"b2.self":int(u==v),"b3.d0":d0,"b3.d1":d1,"b3.committed_pair":len(stored),
            "b4.d":dist[u].get(v,n+1),"b4.same_component":int(component_index[u]==component_index[v]),
            "b4.common":len(a&b),"b4.jaccard":len(a&b)/max(1,len(a|b)),
            "b4.length3_paths":sum(graph.has_edge(i,j) for i in a for j in b if i!=j and i!=v and j!=u),
            "b4.link_is_bridge":int(frozenset((u,v)) in bridges),"b4.components_min":min(component_size[u],component_size[v]),
            "b4.components_max":max(component_size[u],component_size[v]),
            "b4.neighbor_mean0":neigh_mean[0],"b4.neighbor_mean1":neigh_mean[1],
            "b5.pair_winding_rank":basis_rank(winding),
            "b5.pair_winding_content":max((int(np.gcd.reduce(abs(x))) for x in winding),default=0)})
        # A unique witnessed shortest path with one voltage for each edge
        # provides an observed transport. No tie is broken with a node ID.
        path_vector=None
        if u!=v and v in dist[u]:
            here=u
            path_vector=np.zeros(3,dtype=np.int64)
            while here!=v:
                nxt=[j for j in neighbor[here] if j in dist[v] and dist[v][j]==dist[v][here]-1]
                if len(nxt)!=1:
                    path_vector=None
                    break
                j=nxt[0]
                link=by_pair[tuple(sorted((here,j)))]
                if len(link)!=1:
                    path_vector=None
                    break
                path_vector+=link[0] if here<j else -link[0]
                here=j
        yield (u,v),desc,(label,u==v),stored,path_vector

def image_context(loop,stored,path_vector):
    # img coordinate sign/count only describes the fixed native output alphabet.
    # Its number of nonzero entries is preserved by signed axis permutation,
    # not by general GL(3,Z) or vertex switching.
    out=np.zeros((27,6),dtype=np.float32)
    out[:,0]=np.count_nonzero(DIRECTIONS,axis=1)
    if stored:
        d=DIRECTIONS[:,None,:]-np.asarray(stored)[None,:,:]
        if loop:
            d2=DIRECTIONS[:,None,:]+np.asarray(stored)[None,:,:]
            out[:,1]=np.maximum((d==0).all(2),(d2==0).all(2)).sum(1)
            out[:,2]=np.minimum(np.gcd.reduce(abs(d),axis=2),np.gcd.reduce(abs(d2),axis=2)).min(1)
        else:
            out[:,1]=(d==0).all(2).sum(1)
            out[:,2]=np.gcd.reduce(abs(d),axis=2).min(1)
    if path_vector is not None:
        out[:,3]=1
        residual=DIRECTIONS-path_vector
        out[:,4]=np.gcd.reduce(abs(residual),axis=1)
        out[:,5]=(residual==0).all(1)
    return out
