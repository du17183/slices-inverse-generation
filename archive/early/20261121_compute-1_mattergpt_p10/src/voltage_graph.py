"""Exact colored voltage-graph equivalence for fixed quotient cells."""
from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property, lru_cache
from itertools import combinations, product
from math import lcm

import networkx as nx
from sympy import Matrix
from sympy.matrices.normalforms import hermite_normal_form

ZERO = (0, 0, 0)
POSITIVE_LIMITS = (20_000, 3_000)


def neg(v):
    return tuple(-x for x in v)


def add(a, b):
    return tuple(x+y for x,y in zip(a,b,strict=True))


def sub(a, b):
    return add(a,neg(b))


def signed_key(t):
    return min(t,neg(t))


@dataclass(frozen=True)
class Graph:
    symbols: tuple
    edges: tuple

    @classmethod
    def from_edges(cls, symbols, edges):
        symbols=tuple(symbols)
        keys=set()
        for i,j,shift in edges:
            if not (0<=i<len(symbols) and 0<=j<len(symbols)):
                raise ValueError("edge index outside element block")
            t=tuple(int(x) for x in shift)
            if len(t)!=3:
                raise ValueError("voltage must have three entries")
            keys.add(min((i,j,t),(j,i,neg(t))))
        return cls(symbols,tuple(sorted(keys)))

    @cached_property
    def bundles(self):
        pairs=defaultdict(list)
        for i,j,t in self.edges:
            pairs[i,j].append(t)
        return dict(pairs)

    @cached_property
    def skeleton(self):
        graph=nx.Graph()
        graph.add_nodes_from((i,{"color":z}) for i,z in enumerate(self.symbols))
        graph.add_edges_from((i,j,{"m":str(len(t))}) for (i,j),t in self.bundles.items())
        return graph

    @cached_property
    def bucket(self):
        return (len(self.symbols),len(self.edges),
                nx.weisfeiler_lehman_graph_hash(self.skeleton,node_attr="color",edge_attr="m",iterations=3))

    def relabel(self, mapping):
        inverse={j:i for i,j in enumerate(mapping)}
        return Graph.from_edges(
            [self.symbols[j] for j in mapping],
            [(inverse[i],inverse[j],t) for i,j,t in self.edges],
        )


def centroid_normal_form(graph):
    """Switching-free voltages with a common integer scale for tree means."""
    scale=lcm(*(len(v) for (i,j),v in graph.bundles.items() if i!=j))
    tree_nodes={}
    for root in range(len(graph.symbols)):
        if root in tree_nodes:
            continue
        tree_nodes[root]=ZERO
        queue=[root]
        for i in queue:
            for j in sorted(graph.skeleton[i]):
                if j in tree_nodes:
                    continue
                group=graph.bundles[min(i,j),max(i,j)]
                mean=tuple(sum(axis)*(scale//len(group)) for axis in zip(*group))
                tree_nodes[j]=add(tree_nodes[i],mean if i<j else neg(mean))
                queue.append(j)
    return {
        (i,j):tuple(sorted(
            (signed_key(tuple(x*scale for x in t)) if i==j else
             sub(tuple(x*scale for x in t),sub(tree_nodes[j],tree_nodes[i])))
            for t in bundle))
        for (i,j),bundle in graph.bundles.items()
    }


def cross(a,b):
    x,y,z=a
    i,j,k=b
    return (y*k-z*j,z*i-x*k,x*j-y*i)


def dot(a,b):
    return sum(x*y for x,y in zip(a,b,strict=True))


def independent(basis,v):
    return (v!=ZERO if not basis else cross(basis[0],v)!=ZERO if len(basis)==1
            else dot(cross(*basis),v)!=0 if len(basis)==2 else False)


def choose_anchors(normal):
    basis=[]
    origins=[]
    for pair in sorted(normal,key=lambda ij:(len(normal[ij]),ij[0]==ij[1],ij)):
        for v in normal[pair]:
            if independent(basis,v):
                basis.append(v)
                origins.append(pair)
            if len(basis)==3:
                return tuple(basis),tuple(origins)
    return tuple(basis),tuple(origins)


def coordinates(normal,basis):
    # Project to a nonsingular set of coordinates, then solve all vectors exactly.
    rank=len(basis)
    for axes in combinations(range(3),rank):
        a=Matrix([[v[i] for v in basis] for i in axes])
        if a.det()!=0:
            break
    inv=a.inv()
    scale=lcm(*(int(x.q) for x in inv))
    coeff=tuple(tuple(int(x*scale) for x in inv.row(j)) for j in range(rank))
    return scale,{
        pair:tuple(tuple(sum(c*v[i] for c,i in zip(row,axes,strict=True)) for row in coeff)
                   for v in group) for pair,group in normal.items()
    }


@lru_cache(maxsize=4096)
def row_lattice(anchors):
    hnf=hermite_normal_form(Matrix(anchors))
    return tuple(tuple(int(x) for x in row) for row in hnf.tolist())


def candidate_voltages(bundle, loop):
    if loop:
        return sorted({t for v in bundle for t in (v,neg(v))})
    return bundle


def map_bundle(weights, sources, loop, scale):
    result=[]
    for w in weights:
        vs=[sum(c*v for c,v in zip(w,col,strict=True)) for col in sources]
        if any(x%scale for x in vs):
            return None
        t=tuple(x//scale for x in vs)
        result.append(signed_key(t) if loop else t)
    return tuple(sorted(result))


@dataclass
class Equivalence:
    verdict: str
    node_maps: int=0
    candidates: int=0
    node_map: tuple=()
    basis_a: tuple=()
    basis_b: tuple=()


def equivalent(a,b,candidate_cap=POSITIVE_LIMITS[0],map_cap=POSITIVE_LIMITS[1]):
    if a==b:
        return Equivalence("EQUAL",node_map=tuple(range(len(a.symbols))))
    if sorted(a.symbols)!=sorted(b.symbols) or a.bucket!=b.bucket:
        return Equivalence("DIFFERENT")
    gm=nx.algorithms.isomorphism.GraphMatcher(
        a.skeleton,b.skeleton,
        node_match=lambda x,y:x["color"]==y["color"],
        edge_match=lambda x,y:x["m"]==y["m"])
    a_norm=centroid_normal_form(a)
    a_basis,origins=choose_anchors(a_norm)
    rank=len(a_basis)
    if rank:
        scale,weights=coordinates(a_norm,a_basis)
        a_lattice=row_lattice(a_basis)
    result=Equivalence("DIFFERENT")
    for mapping in gm.isomorphisms_iter():
        if result.node_maps>=map_cap:
            result.verdict="UNKNOWN"
            return result
        result.node_maps+=1
        perm=tuple(mapping[i] for i in range(len(a.symbols)))
        b_norm=centroid_normal_form(b.relabel(perm))
        if len(choose_anchors(b_norm)[0])!=rank:
            continue
        if not rank:
            return Equivalence("EQUAL",result.node_maps,result.candidates,perm)
        options=[candidate_voltages(b_norm[pair],pair[0]==pair[1]) for pair in origins]
        for b_basis in product(*options):
            if result.candidates>=candidate_cap:
                result.verdict="UNKNOWN"
                return result
            result.candidates+=1
            chosen=[]
            for v in b_basis:
                if not independent(chosen,v):
                    break
                chosen.append(v)
            if len(chosen)!=rank:
                continue
            source=tuple(zip(*b_basis))
            if all(map_bundle(weights[pair],source,pair[0]==pair[1],scale)==group
                   for pair,group in b_norm.items()) and row_lattice(b_basis)==a_lattice:
                return Equivalence("EQUAL",result.node_maps,result.candidates,perm,a_basis,b_basis)
    return result
