"""Exact colored voltage multigraph witnesses and chart transformations."""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from itertools import islice

import networkx as nx
import numpy as np

SIGNS={"-":-1,"o":0,"+":1}
ZERO=(0,0,0)

@dataclass(frozen=True)
class Graph:
    elements: tuple
    edges: tuple
    space_group: int | None = None

def parse(native,text):
    t=text.split()
    start=native._first_element_index(t)
    assert start is not None
    stop=next((i for i in range(start,len(t)) if t[i].isascii() and t[i].isdecimal()),len(t))
    assert stop>start and stop<len(t) and (len(t)-stop)%3==0
    lex=t[stop:]
    if any(not x.isascii() or not x.isdecimal() or int(x)>=stop-start for x in lex[::3]+lex[1::3]):
        raise ValueError("endpoint")
    if any(len(w)!=3 or set(w)-SIGNS.keys() for w in lex[2::3]):
        raise ValueError("period")
    native.from_SLICES(text,strategy=4,fix_duplicate_edge=False)
    result=Graph(tuple(native.atom_symbols),tuple((int(u),int(v),*(int(k) for k in n))
                     for (u,v),n in zip(native.edge_indices,native.to_jimages,strict=True)),native.space_group_num)
    original=tuple((int(u),int(v),*(SIGNS[k] for k in n)) for u,v,n in zip(lex[::3],lex[1::3],lex[2::3],strict=True))
    assert result.edges==original
    return result

def reverse(e):
    return (e[1],e[0],*(-x for x in e[2:]))

def normalize(e):
    return min(tuple(e),reverse(e))

def bag(edges):
    return Counter(map(normalize,edges))

def record(edges):
    return sorted(bag(edges).items())

def digraph(graph):
    d=nx.DiGraph()
    d.add_nodes_from((i,{"element":el}) for i,el in enumerate(graph.elements))
    pairs=defaultdict(list)
    for e in graph.edges:
        for a in (e,reverse(e)):
            pairs[a[:2]].append(a[2:])
    for (u,v),values in pairs.items():
        d.add_edge(u,v,voltages=tuple(sorted(values)))
    return d

def maps(left,right,limit=2):
    """Enumerate at most two same-chart maps. Direction is accounted for in voltage arcs."""
    if (len(left.elements)!=len(right.elements) or len(left.edges)!=len(right.edges)
        or Counter(left.elements)!=Counter(right.elements)):
        return []
    matcher=nx.algorithms.isomorphism.DiGraphMatcher(
        digraph(left),digraph(right),
        node_match=lambda a,b:a["element"]==b["element"],edge_match=lambda a,b:a["voltages"]==b["voltages"])
    return [tuple(m[i] for i in range(len(left.elements))) for m in islice(matcher.isomorphisms_iter(),limit)]

def transport(edges,node_map):
    return tuple((node_map[e[0]],node_map[e[1]],*e[2:]) for e in edges)

def align_slots(left,right,node_map):
    """Map slot identity in a same-chart graph. Equal parallel copies are indistinguishable."""
    candidates=defaultdict(deque)
    for j,e in enumerate(right):
        candidates[normalize(e)].append(j)
    slots=[]
    for e,m in zip(left,transport(left,node_map),strict=True):
        j=candidates[normalize(m)].popleft()
        sign=1 if m==right[j] else -1
        assert m==(right[j] if sign==1 else reverse(right[j]))
        slots.append((j,sign))
    return slots

def forest_cycles(nodes,edges):
    """Gauge fixing for fixed node IDs, oriented edge slots and their fixed traversal."""
    adjacency=[[] for _ in range(nodes)]
    for e in edges:
        for a in (e,reverse(e)):
            adjacency[a[0]].append((a[1],np.array(a[2:],dtype=np.int64)))
    potentials={}
    for root in range(nodes):
        if root in potentials:
            continue
        potentials[root]=np.zeros(3,dtype=np.int64)
        queue=deque([root])
        while queue:
            u=queue.popleft()
            for v,n in adjacency[u]:
                if v not in potentials:
                    potentials[v]=potentials[u]+n
                    queue.append(v)
    return np.asarray([np.asarray(e[2:])+potentials[e[0]]-potentials[e[1]] for e in edges],dtype=np.int64).reshape(-1,3)

def canonical_chart(graph):
    """Column lattice normal form after fixing node/edge correspondence."""
    from sympy import Matrix
    from sympy.matrices.normalforms import hermite_normal_form
    c=forest_cycles(len(graph.elements),graph.edges)
    if len(c)==0:
        return ()
    return tuple(map(tuple,hermite_normal_form(Matrix(c.tolist())).tolist()))

def chart_transform(g,node_map,U,shifts,order,flips):
    U=np.asarray(U,dtype=np.int64)
    inverse=np.rint(np.linalg.inv(U)).astype(np.int64)
    assert np.array_equal(U@inverse,np.eye(3,dtype=np.int64))
    new_elements=[None]*len(g.elements)
    for i,j in enumerate(node_map):
        new_elements[j]=g.elements[i]
    edges=[]
    for old,flip in zip(order,flips,strict=True):
        u,v,*n=g.edges[old]
        d=EMAIL_REDACTED(n)+shifts[u]-shifts[v]
        e=(node_map[u],node_map[v],*map(int,d))
        edges.append(reverse(e) if flip else e)
    return Graph(tuple(new_elements),tuple(edges),g.space_group),inverse

def pullback_slots(transformed,node_map,order,flips):
    ids=np.argsort(node_map).tolist()
    original=[None]*len(order)
    for e,k,flip in zip(transformed.edges,order,flips,strict=True):
        a=reverse(e) if flip else e
        original[k]=(ids[a[0]],ids[a[1]],*a[2:])
    return Graph(tuple(transformed.elements[j] for j in node_map),tuple(original),transformed.space_group)

def basis_rank(vectors):
    r=[]
    for a in vectors:
        if not np.any(a):
            continue
        if not r:
            r.append(a)
        elif len(r)==1:
            if np.any(np.cross(r[0],a)):
                r.append(a)
        elif np.dot(np.cross(r[0],r[1]),a):
            return 3
    return len(r)
