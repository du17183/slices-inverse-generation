"""Independent forest, integer incidence and SLICES source-matrix reconstruction."""
from collections import defaultdict
from contextlib import redirect_stdout, redirect_stderr
import io
import re

import networkx as nx
import numpy as np
from sympy import Matrix, ZZ
from sympy.matrices.normalforms import smith_normal_form
from slices.tobascco_net import Net
from graph53 import parse as parse_raw, record as exact_record

from common74 import NA


def spectral(a):
    singular=np.linalg.svd(a,compute_uv=False)
    tol=max(a.shape,default=0)*np.finfo(np.float64).eps*(singular[0] if singular.size else 0.)
    retained=singular[singular>tol]
    rank=len(retained)
    return dict(shape=list(a.shape),rank=rank,singular_values=singular.tolist(),tol=float(tol),
                nullity=a.shape[1]-rank,
                condition_nonzero=float(retained[0]/retained[-1]) if rank else None,
                condition_full=float(retained[0]/retained[-1]) if rank and rank==min(a.shape) else None)


def data(parser,text):
    raw=parse_raw(parser,text)
    parser.from_SLICES(text,strategy=4,fix_duplicate_edge=True)
    edges=np.concatenate((parser.edge_indices,parser.to_jimages),axis=1).astype(np.int64)
    expected=set()
    for u,v,x,y,z in raw.edges:
        expected.add((u,v,x,y,z) if u<=v else (v,u,-x,-y,-z))
    assert sorted(expected)==[tuple(e) for e in edges.tolist()]
    return raw,edges,list(parser.atom_symbols),parser.space_group_num


def tuple_text(elements,edges,head=()):
    return " ".join([*head,*elements,*(str(x) if i<2 else "".join("-o+"[j+1] for j in x)
                      for edge in edges for i,x in enumerate((int(edge[0]),int(edge[1]),edge[2:])))])


def graph_matrices(n,edges):
    m=len(edges)
    graph=nx.MultiDiGraph()
    incidence=np.zeros((m,n),dtype=np.int64)
    for j,(u,v,*_) in enumerate(edges.tolist()):
        graph.add_edge(u,v,key=j,index=j)
        incidence[j,u]-=1
        incidence[j,v]+=1
    assert set(graph.nodes())==set(range(n)), "fixture or parser input contains uncovered nodes"
    forest=nx.minimum_spanning_tree(graph.to_undirected())
    tree_edges={attrs["index"] for _,_,attrs in forest.edges(data=True)}
    components=sorted([sorted(c) for c in nx.connected_components(graph.to_undirected())])
    cycle=[]
    for u,v,j in graph.edges(keys=True):
        if j in tree_edges:continue
        basis=np.zeros(m,dtype=np.int64)
        route=nx.shortest_path(forest,u,v)
        for a,b in zip(route[:-1],route[1:]):
            k=next(iter(forest[a][b]))
            basis[k]=1 if edges[k,0]==a else -1
        basis[j]=1 if u==v else -1
        cycle.append(basis)
    cycle=np.asarray(cycle,dtype=np.int64).reshape(-1,m)
    k=len(components)
    assert len(tree_edges)==n-k and cycle.shape[0]==m-n+k
    assert not np.any(cycle@incidence)
    comp_by_node={v:i for i,comp in enumerate(components) for v in comp}
    cursor=[len(c) for c in components]
    starred=[]
    for v in graph.nodes():
        ci=comp_by_node[v]
        if cursor[ci]>1:starred.append(v)
        cursor[ci]-=1
    cocycle=-incidence[:,starred].T
    expected=np.vstack((cycle,cocycle))
    return graph,forest,components,incidence,cycle,cocycle,expected


def subgroups(components,cycle,edges):
    vectors=cycle@edges[:,2:]
    keys=[]
    total=0
    infinite=False
    for group in components:
        idx=[i for i,row in enumerate(cycle) if int(edges[np.flatnonzero(row)[0],0]) in group]
        basis=vectors[idx]
        smith=smith_normal_form(Matrix(basis.T.tolist()),domain=ZZ) if basis.size else None
        diag=[abs(int(smith[i,i])) for i in range(min(smith.shape)) if smith[i,i]] if smith is not None else []
        rank=len(diag)
        count=int(np.prod(diag)) if rank==3 else None
        infinite|=count is None
        total+=count or 0
        keys.append(dict(nodes=group,cycles=idx,voltage_generators=basis.tolist(),smith_invariants=diag,
                         rank=rank,lift_components=count if count is not None else "COUNTABLY_INFINITE",
                         free_quotient_rank=3-rank))
    return keys, "COUNTABLY_INFINITE" if infinite else total


def verify_original(parser,seed,cycle,cocycle,target):
    """Run only frozen graph, cycle/cocycle and RHS construction."""
    buf=io.StringIO()
    with redirect_stdout(buf),redirect_stderr(buf):
        np.random.seed(seed)
        x,v=parser.convert_graph()
        net=Net(x,dim=3)
        net.voltage=v
        net.simple_cycle_basis()
        rc=net.get_lattice_basis()
        net.get_cocycle_basis()
        native_cc=net.cycle_cocycle
        native_right=(net.cycle_rep if net.cocycle_rep is None else np.vstack((net.cycle_rep,net.cocycle_rep)))
        assert np.array_equal(net.cycle,cycle)
        if net.cocycle is None:
            assert cocycle.shape[0]==0
        else:
            assert np.array_equal(net.cocycle,cocycle)
        assert np.array_equal(native_right,target)
        inverse=net.cycle_cocycle_I
        error=None
        try:
            net.periodic_rep=native_right
            _=net.lattice_arcs
        except ValueError as exc:
            error=str(exc)
    return dict(warnings=buf.getvalue(),lattice_return=rc,
                left=list(inverse.shape),right=list(native_right.shape),dot_failure=error,
                original_cycle_cocycle=np.asarray(native_cc),original_periodic_rep=np.asarray(native_right),
                original_inverse=np.asarray(inverse),
                native_lattice_cycles=net.lattice_basis if rc==1 else np.empty((0,len(v))))


def analyse(parser, text, seed):
    raw,edges,elements,sg=data(parser,text)
    n,m=len(elements),len(edges)
    graph,forest,components,A,C,F,B=graph_matrices(n,edges)
    k=len(components)
    V=edges[:,2:]
    rhs=np.vstack((C@V,np.zeros((n-1,3),dtype=np.int64)))
    spare=np.vstack((C@V,np.zeros((n-k,3),dtype=np.int64)))
    original=verify_original(parser,seed,C,F,rhs)
    arcs=np.linalg.solve(B,spare)
    # Independently solve incidence on reduced columns with one root per component.
    roots=[group[0] for group in components]
    used=sorted(set(range(n))-set(roots))
    comp_coordinates=np.zeros((n,3))
    if used:
        comp_coordinates[used]=np.linalg.lstsq(A[:,used],arcs-V,rcond=None)[0]
    residual=float(np.max(np.abs(A@comp_coordinates + V-arcs)))
    assert residual < 1e-9 and np.array_equal(C@A,np.zeros((len(C),n),dtype=np.int64))
    Z=np.zeros((n,k),dtype=np.int64)
    for j,comp in enumerate(components):Z[comp,j]=1
    assert not np.any(A@Z)
    diagnostics={name:spectral(q) for name,q in
                 (("incidence",A),("one_anchor",A[:,1:]),("cycle",C),
                  ("independent_cocycle",F),("original_arc_matrix",B))}
    assert diagnostics["incidence"]["rank"]==diagnostics["one_anchor"]["rank"]==n-k
    assert diagnostics["original_arc_matrix"]["rank"]==m
    H_i,lift=subgroups(components,C,edges)
    all_volt=C@V
    pooled_rank=int(Matrix(all_volt.tolist()).rank()) if all_volt.size else 0
    a=original.pop("original_cycle_cocycle")
    b=original.pop("original_periodic_rep")
    inv=original.pop("original_inverse")
    lattice_cycles=original.pop("native_lattice_cycles")
    assert np.array_equal(a,B) and np.array_equal(b,rhs)
    matrices=dict(raw_edges=np.asarray(raw.edges,dtype=np.int64),edges=edges,incidence=A,cycle=C,cocycle=F,
                  arc_matrix=B,arc_inverse=inv,original_rhs=rhs,
                  proof_rhs=spare,voltage=V,lattice_cycles=lattice_cycles,
                  component_indicator_basis=Z,anchor0_relative_nullspace=Z[1:,1:],
                  within_component_fractional_gauge=comp_coordinates,within_component_arcs=arcs)
    row=dict(nodes=n,raw_edges=len(raw.edges),edges=m,elements=elements,space_group=sg,quotient_components=k,
             matrix_components=nx.number_connected_components(nx.from_numpy_array(np.abs(A)EMAIL_REDACTED(A))),
             component_nodes=components,voltage_groups=H_i,lift_components=lift,pooled_voltage_rank=pooled_rank,
             rank_deficit_vs_connected=n-1-diagnostics["one_anchor"]["rank"],
             scalar_nullity=k,anchor0_scalar_nullity=k-1,cartesian_relative_dof=3*(k-1),
             quotient_arc_reference_rank=m,exact_incidence_rank=n-k,exact_arc_rank=m,
             reference_nodes=roots,endpoint_arc_residual=residual,
             native=original,spectra=diagnostics,diagnostic_zero_relative_geometry=NA)
    return row,matrices
