"""Exact witness within a bounded search for equal-size periodic graph quotients."""
from contextlib import contextmanager
import signal

import networkx as nx

from periodic_graph_equivalence import orientations,basis_rows,normalize,solve_unimodular,transform_matches,tree_offsets,matvec
from periodic_graph_validator import cross,dot,edge_key,graph_state,neg
from p19_common import gkeys

IDENTITY=((1,0,0),(0,1,0),(0,0,1))


class Limit(Exception):
    pass


@contextmanager
def deadline(seconds):
    def timeout(*_args):
        raise Limit("wall limit")
    handler=signal.signal(signal.SIGALRM,timeout)
    signal.setitimer(signal.ITIMER_REAL,seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL,0.)
        signal.signal(signal.SIGALRM,handler)


def quotient_signature(g):
    q,edges=orientations(g.edges,len(g.symbols))
    simple=nx.Graph()
    for i in q:
        simple.add_node(("n",i),label="site")
    for (i,j),values in edges.items():
        e=("e",i,j)
        simple.add_node(e,label=f"edge_{len(values)}_{i==j}")
        simple.add_edge(("n",i),e)
        simple.add_edge(("n",j),e)
    return len(g.symbols),len(gkeys(g)),nx.weisfeiler_lehman_graph_hash(simple,node_attr="label",iterations=3)


def check_witness(a,b,mapping,u,gauge):
    if abs(dot(u[0],cross(u[1],u[2])))!=1:
        return False
    if len(set(mapping))!=len(b.symbols) or any(a.symbols[i]!=b.symbols[j] for i,j in enumerate(mapping)):
        return False
    computed=set()
    for i,j,v in gkeys(a):
        w=tuple(x+gauge[j][k]-gauge[i][k] for k,x in enumerate(matvec(v,u)))
        computed.add(edge_key(mapping[i],mapping[j],w))
    return computed==gkeys(b)


def relation(a,b,budget=3500,seconds=2.,rank_hint=None):
    symbols1,symbols2=a.symbols,b.symbols
    if sorted(symbols1)!=sorted(symbols2):
        return "DIFFERENT_SPECIES",None
    if symbols1==symbols2 and gkeys(a)==gkeys(b):
        map_=list(range(len(symbols1)))
        return "EQUIVALENT",dict(mapping=map_,basis=IDENTITY,gauge=[(0,0,0)]*len(map_),identity=True)
    if len(gkeys(a))!=len(gkeys(b)):
        return "DIFFERENT_EDGE_COUNT",None
    n=len(symbols1)
    if not n:
        return "INCONCLUSIVE_EMPTY",None
    try:
        with deadline(seconds):
            return search(a,b,budget,rank_hint)
    except Limit:
        return "INCONCLUSIVE_TIME_LIMIT",None


def search(a,b,budget,rank_hint):
    from itertools import product
    n=len(a.symbols)
    q,pair_a=orientations(a.edges,n)
    r,pair_b=orientations(b.edges,n)
    nx.set_node_attributes(q,dict(enumerate(a.symbols)),"element")
    nx.set_node_attributes(r,dict(enumerate(b.symbols)),"element")
    matcher=nx.algorithms.isomorphism.MultiGraphMatcher(q,r,node_match=lambda x,y:x["element"]==y["element"])
    if not nx.is_connected(q) or not nx.is_connected(r):
        return "INCONCLUSIVE_DISCONNECTED",None
    if not matcher.is_isomorphic():
        return "DIFFERENT_QUOTIENT",None
    if rank_hint is None:
        tmp=[graph_state(g.symbols,g.edges) for g in (a,b)]
        values=[(x["periodic_rank"],x["lattice_index"]) for x in tmp]
    else:
        values=rank_hint
    if values[0]!=values[1]:
        return "DIFFERENT_WINDING",None
    if values[0][0]!=3:
        return "INCONCLUSIVE_RANK",None
    tree=list(nx.bfs_edges(q,0))

    def edges(pairs,i,j):
        return pairs[i,j] if i<=j else [neg(v) for v in pairs[j,i]]
    va=tree_offsets(tree,[edges(pair_a,i,j)[0] for i,j in tree])
    wa=normalize(pair_a,va)
    checks=0

    def witness(bij,vb,U):
        perm=[bij[i] for i in range(n)]
        gauge=[tuple(y-x for x,y in zip(matvec(va[i],U),vb[i],strict=True)) for i in range(n)]
        if not check_witness(a,b,perm,U,gauge):
            raise AssertionError("periodic graph certificate does not roundtrip")
        return "EQUIVALENT",dict(mapping=perm,basis=U,gauge=gauge,identity=False)

    for bij in matcher.isomorphisms_iter():
        relabeled={(i,j):edges(pair_b,bij[i],bij[j]) for i,j in pair_a}
        for picked in product(*(edges(relabeled,i,j) for i,j in tree)):
            checks+=1
            if checks>budget:
                return "INCONCLUSIVE_SEARCH_BUDGET",None
            vb=tree_offsets(tree,picked)
            wb=normalize(relabeled,vb)
            if transform_matches(wa,wb,IDENTITY):
                return witness(bij,vb,IDENTITY)
            base=basis_rows(wa,wb)
            if len(base)!=3:
                continue
            options=[[v for x in wb[key] for v in ((x,neg(x)) if key[0]==key[1] else (x,))] for key,_ in base]
            for target in product(*options):
                checks+=1
                if checks>budget:
                    return "INCONCLUSIVE_SEARCH_BUDGET",None
                U=solve_unimodular([item[1] for item in base],target)
                if U is not None and transform_matches(wa,wb,U):
                    return witness(bij,vb,U)
    return "DIFFERENT_PERIODIC",None
