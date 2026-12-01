"""Species-preserving periodic graph isomorphism with an explicit bounded search.

Coordinates are integer row voltages. A candidate equivalence uses site-image gauges
and one unimodular transform, v' = v U + offset[j] - offset[i].
"""
from collections import Counter, defaultdict
from itertools import product

import networkx as nx

from periodic_graph_validator import ZERO, add, cross, dot, edge_key, graph_state, integer_rank, neg, sub


def orientations(edges, n):
    graph = nx.MultiGraph()
    graph.add_nodes_from(range(n))
    by_pair = defaultdict(set)
    for i, j, v in {edge_key(i,j,s) for i,j,s in edges}:
        by_pair[i,j].add(v)
        graph.add_edge(i,j)
    return graph, {k: sorted(vs) for k,vs in by_pair.items()}


def tree_offsets(tree, voltages):
    offsets = {0:ZERO}
    for (a,b), v in zip(tree,voltages,strict=True):
        offsets[b] = add(offsets[a],v)
    return offsets


def normalize(pairs, offsets):
    by_pair = {}
    for (a,b), vs in pairs.items():
        rows = [sub(add(offsets[a],v),offsets[b]) for v in vs]
        by_pair[a,b] = Counter(min(v,neg(v)) if a==b else v for v in rows)
    return by_pair


def basis_rows(normalized, candidate_options):
    chosen = []
    for pair in sorted(normalized,key=lambda k:(len(candidate_options[k]) * (2 if k[0]==k[1] else 1),k)):
        for v in normalized[pair]:
            if integer_rank([row for _,row in chosen]+[v]) > len(chosen):
                chosen.append((pair,v))
                if len(chosen)==3:
                    return chosen
    return chosen


def matvec(v,m):
    return tuple(sum(v[i]*m[i][j] for i in range(3)) for j in range(3))


def transform_matches(a,b,m):
    for (i,j), rows in a.items():
        translated=Counter()
        for v,count in rows.items():
            w=matvec(v,m)
            translated[min(w,neg(w)) if i==j else w] += count
        if translated != b[i,j]:
            return False
    return True


def solve_unimodular(src,target):
    a,b,c=src
    cofactors=[cross(b,c),cross(c,a),cross(a,b)]
    determinant=dot(a,cofactors[0])
    nums=tuple(tuple(sum(cofactors[k][i]*target[k][j] for k in range(3)) for j in range(3))
               for i in range(3))
    if any(x % determinant for row in nums for x in row):
        return None
    result=tuple(tuple(x//determinant for x in row) for row in nums)
    return result if abs(dot(result[0],cross(result[1],result[2])))==1 else None


def equivalent(a,b,budget=3500):
    if sorted(a.symbols)!=sorted(b.symbols):
        return "DIFFERENT_SPECIES"
    n=len(a.symbols)
    p, ap=orientations(a.edges,n)
    q, bp=orientations(b.edges,n)
    nx.set_node_attributes(p,dict(enumerate(a.symbols)),"element")
    nx.set_node_attributes(q,dict(enumerate(b.symbols)),"element")
    match=nx.algorithms.isomorphism.MultiGraphMatcher(
        p,q,node_match=lambda x,y:x["element"]==y["element"])
    if not match.is_isomorphic():
        return "DIFFERENT_QUOTIENT"
    if not n or not nx.is_connected(p) or not nx.is_connected(q):
        return "INCONCLUSIVE_DISCONNECTED"
    aa,bb=(graph_state(g.symbols,g.edges) for g in (a,b))
    if aa["periodic_rank"] != bb["periodic_rank"] or aa["lattice_index"] != bb["lattice_index"]:
        return "DIFFERENT_WINDING"
    tree=list(nx.bfs_edges(p,0))

    def edges_at(pairs,i,j):
        return pairs[i,j] if i<=j else [neg(v) for v in pairs[j,i]]

    av=tree_offsets(tree,[edges_at(ap,i,j)[0] for i,j in tree])
    aw=normalize(ap,av)
    max_checks=budget
    identity=((1,0,0),(0,1,0),(0,0,1))
    for mapping in match.isomorphisms_iter():
        raw_b={(i,j):edges_at(bp,mapping[i],mapping[j]) for i,j in ap}
        btree=product(*(edges_at(raw_b,i,j) for i,j in tree))
        for tree_v in btree:
            bw=normalize(raw_b,tree_offsets(tree,tree_v))
            max_checks-=1
            if max_checks < 0:
                return "INCONCLUSIVE_SEARCH_BUDGET"
            if transform_matches(aw,bw,identity):
                return "EQUIVALENT"
            base=basis_rows(aw,bw)
            if len(base)!=3:
                continue
            possible=[[q for w in bw[key] for q in ([w,neg(w)] if key[0]==key[1] else [w])] for key,_ in base]
            src=[item[1] for item in base]
            for target in product(*possible):
                max_checks-=1
                if max_checks < 0:
                    return "INCONCLUSIVE_SEARCH_BUDGET"
                m=solve_unimodular(src,target)
                if m is not None and transform_matches(aw,bw,m):
                    return "EQUIVALENT"
    return "DIFFERENT_PERIODIC" if aa["periodic_rank"]==3 else "INCONCLUSIVE_RANK_LT3"
