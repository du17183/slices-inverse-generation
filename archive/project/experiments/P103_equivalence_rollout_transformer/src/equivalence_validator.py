"""Replay exact edge-slot witnesses without deduplicating loops or parallel edges."""
from collections import Counter,defaultdict,deque
from functools import lru_cache

from common103 import *
from graph53 import Graph as Recorded, maps, parse as parse_native, reverse, bag
from voltage_graph import Graph, equivalent
from slices.core import SLICES

SIGNS={-1:"-",0:"o",1:"+"}

@lru_cache(maxsize=1)
def native():
    return SLICES(graph_method="econnn",relax_model="none")

@lru_cache(maxsize=12000)
def parse(text):
    if not text:return None
    try:
        return parse_native(native(),text)
    except (ValueError, AssertionError, IndexError, KeyError, StopIteration, TypeError):
        return None

def raw_fingerprint(g):
    return digest(stable(dict(elements=g.elements,space_group=g.space_group,edges=sorted(bag(g.edges).items()))))

def slot_bijection(a,b,p):
    """Return canonical-edge to view-edge mapping, preserving full multiplicity."""
    assert sorted(p)==list(range(len(a.elements))) and len(a.edges)==len(b.edges)
    assert all(z==b.elements[p[i]] for i,z in enumerate(a.elements))
    by=defaultdict(deque)
    for i,e in enumerate(b.edges):by[min(e,reverse(e))].append(i)
    assignments=[]
    for x,y,*t in a.edges:
        e=(p[x],p[y],*t)
        options=by[min(e,reverse(e))]
        if not options:raise ValueError("missing corresponding periodic multiedge")
        j=options.popleft()
        sign=1 if b.edges[j]==e else -1
        assert b.edges[j]==(e if sign==1 else reverse(e))
        assignments.append([j,sign])
    assert all(not o for o in by.values())
    return assignments

def direct(a,b,preferred=None):
    if a is None or b is None or a.space_group!=b.space_group or Counter(a.elements)!=Counter(b.elements) or len(a.edges)!=len(b.edges):
        return None
    candidate=[]
    if preferred is not None:candidate.append(tuple(preferred))
    if a.elements==b.elements:candidate.append(tuple(range(len(a.elements))))
    for p in candidate:
        try:
            return tuple(p),slot_bijection(a,b,p)
        except (AssertionError,ValueError):
            pass
    matches=maps(a,b,limit=1)
    if matches:
        p=matches[0]
        return tuple(p),slot_bijection(a,b,p)
    return None

class MultisetGraph(Graph):
    @classmethod
    def from_edges(cls,symbols,edges):
        keep=[]
        for u,v,t in edges:
            assert 0<=u<len(symbols) and 0<=v<len(symbols)
            t=tuple(map(int,t))
            keep.append(min((u,v,t),(v,u,tuple(-w for w in t))))
        return cls(tuple(symbols),tuple(sorted(keep)))

    def relabel(self,mapping):
        inv={v:i for i,v in enumerate(mapping)}
        return self.from_edges([self.symbols[j] for j in mapping],[(inv[i],inv[j],t) for i,j,t in self.edges])

def voltage(g):
    return MultisetGraph.from_edges(g.elements,[(a,b,t) for a,b,*t in g.edges])

def general(a,b):
    if a.space_group!=b.space_group:return {"verdict":"DIFFERENT","reason":"different conditioned space group"}
    if direct(a,b):
        return {"verdict":"EQUAL","method":"same-chart exact edge-slot witness"}
    out=equivalent(voltage(a),voltage(b))
    return dict(vars(out),method="bounded P10 gain-graph search with exact edge multiplicity")

def render(header,g):
    def event(e):
        u,v,*vol=e
        return [str(u),str(v),"".join(SIGNS[z] for z in vol)]
    return " ".join([*header,*g.elements,*(w for e in g.edges for w in event(e))])
