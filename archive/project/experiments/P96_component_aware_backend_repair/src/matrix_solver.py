"""Exact graph construction and floating-point checks on per-component systems."""
from collections import defaultdict
from time import perf_counter

import numpy as np
from graph53 import parse
from matrix74 import subgroups
from slices.tobascco_net import Net

from evidence96 import ident


def validated_edges(parser, text):
    raw = parse(parser, text)
    parser.from_SLICES(text, strategy=4, fix_duplicate_edge=True)
    edges = np.column_stack((parser.edge_indices, parser.to_jimages)).astype(np.int64)
    expected = {(u, v, a, b, c) if u <= v else (v, u, -a, -b, -c) for u,v,a,b,c in raw.edges}
    assert [tuple(e) for e in edges.tolist()] == sorted(expected), "Frozen normalization changed"
    assert tuple(parser.atom_symbols) == raw.elements and parser.space_group_num == raw.space_group
    return raw, edges


def forest_system(n, edges):
    """Select a stable spanning forest and keep a column for every oriented edge."""
    v = edges[:, 2:]
    parent = list(range(n))
    adjacency = [[] for _ in parent]
    incidence = np.zeros((len(edges), n), dtype=np.int64)
    tree = set()

    def root(node):
        while node != parent[node]:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for j, (left, right, *_) in enumerate(edges.tolist()):
        incidence[j, left] -= 1
        incidence[j, right] += 1
        a, b = root(left), root(right)
        if a != b:
            parent[b] = a
            tree.add(j)
            adjacency[left].append((right, j, 1))
            adjacency[right].append((left, j, -1))
    groups = defaultdict(list)
    for i in range(n):
        groups[root(i)].append(i)
    components = sorted(groups.values())
    cycles = []
    cycle_owner = []
    owner = {node: i for i,c in enumerate(components) for node in c}
    edge_owner = np.array([owner[int(left)] for left in edges[:,0]], dtype=int)
    for j, (left,right,*_) in enumerate(edges.tolist()):
        if j in tree:
            continue
        queue = [right]
        predecessor = {right: None}
        for u in queue:
            if u == left:
                break
            for q,idx,sign in adjacency[u]:
                if q not in predecessor:
                    predecessor[q] = (u, idx, sign)
                    queue.append(q)
        row = np.zeros(len(edges), dtype=np.int64)
        row[j] = 1
        u = left
        while predecessor[u] is not None:
            u,index,sign = predecessor[u]
            row[index] = sign
        cycles.append(row)
        cycle_owner.append(owner[left])
    cycle = np.asarray(cycles,dtype=np.int64).reshape(len(cycles),len(edges))
    assert len(tree)==n-len(components) and len(cycle)==len(edges)-len(tree)
    assert not np.any(cycle @ incidence)
    free_nodes = [u for c in components for u in c[1:]]
    star = -incidence[:,free_nodes].T
    rhs = np.vstack((cycle @ v, np.zeros((len(star),3),dtype=np.int64)))
    A = np.vstack((cycle,star))
    assert A.shape == (len(edges),len(edges)) and rhs.shape==(len(edges),3)
    return incidence, cycle, star, A, rhs, components, edge_owner, np.asarray(cycle_owner,dtype=int)


def maximum(data):
    return float(np.max(np.abs(data), initial=0.))


def solve(raw, edges, with_periodic_groups=True):
    began=perf_counter()
    n, m = len(raw.elements),len(edges)
    v = edges[:,2:]
    incidence,C,F,A,rhs,groups,edge_owner,cycle_owner = forest_system(n, edges)
    sub, lifts = subgroups(groups,C,edges) if with_periodic_groups else (None,None)
    constructed=perf_counter()
    q=np.zeros((n,3))
    arcs=np.zeros((m,3))
    diagnostics=[]
    for i,group in enumerate(groups):
        slots=np.flatnonzero(edge_owner==i)
        local_C=C[cycle_owner==i][:,slots]
        columns=group[1:]
        local_D=incidence[slots][:,columns]
        local_A=np.vstack((local_C, -local_D.T))
        local_rhs=np.vstack((local_C @ v[slots],np.zeros((len(columns),3))))
        rank=int(np.linalg.matrix_rank(local_A)) if len(slots) else 0
        incidence_rank=int(np.linalg.matrix_rank(local_D)) if len(columns) else 0
        expected_rank=len(group)-1
        if rank!=len(slots) or incidence_rank!=expected_rank:
            raise np.linalg.LinAlgError("Component rank violates spanning-tree certificate")
        if len(slots):
            arcs[slots]=np.linalg.solve(local_A,local_rhs)
        if columns:
            q[columns]=np.linalg.lstsq(local_D,arcs[slots]-v[slots],rcond=None)[0]
        diagnostics.append(dict(nodes=group,edge_slots=slots.tolist(),rank=rank,incidence_rank=incidence_rank,
                                internal_scalar_nullity=1, condition=float(np.linalg.cond(local_A)) if rank else None))
    limit=1e-9*max(1.,maximum(rhs))
    edge_residual=maximum(incidence @ q+v-arcs)
    system_residual=maximum(A @ arcs-rhs)
    if max(edge_residual,system_residual)>limit:
        raise np.linalg.LinAlgError("Original graph residual exceeds frozen contract")
    return dict(incidence=incidence,cycle=C,cocycle=F,matrix=A,rhs=rhs,coordinates=q,arcs=arcs,
                normalized_edges=edges,components=groups,periodic_lift=lifts,voltage_subgroups=sub,
                edge_residual=edge_residual,system_residual=system_residual,residual_limit=limit,
                exact_rank=sum(c["rank"] for c in diagnostics),incidence_rank=sum(c["incidence_rank"] for c in diagnostics),
                scalar_vertex_nullity=len(groups),scalar_nullity_after_global_anchor=len(groups)-1,
                component_diagnostics=diagnostics,construct_s=constructed-began,solve_s=perf_counter()-constructed,
                cert_sha256=ident(dict(elements=list(raw.elements),edges=edges.tolist(),spacegroup=raw.space_group)))


def reproduce_legacy(parser):
    """Reproduce the frozen array operation without evaluating force-field targets."""
    graph, voltages = parser.convert_graph()
    net=Net(graph,dim=3)
    net.voltage=voltages
    net.simple_cycle_basis()
    basis=net.get_lattice_basis()
    net.get_cocycle_basis()
    rhs=net.cycle_rep if net.cocycle_rep is None else np.vstack((net.cycle_rep,net.cocycle_rep))
    net.periodic_rep=rhs
    error=None
    try:
        _=net.lattice_arcs
    except ValueError as exc:
        error=str(exc)
    return dict(matrix=net.cycle_cocycle, inverse=net.cycle_cocycle_I, rhs=rhs, lattice_return=basis,error=error)
