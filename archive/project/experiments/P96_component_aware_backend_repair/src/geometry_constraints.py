"""Common-cell observations, identifiable trilateration and the frozen geometry checks."""
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from status_contract import ConstraintConflict
from distance_geometry import intersection


@dataclass(frozen=True)
class Constraints:
    cell: list | None = None
    edge_vectors: dict = field(default_factory=dict)
    anchors: dict = field(default_factory=dict)
    offsets: tuple = ()
    distances: tuple = ()
    source: str = ""


def vector(x):
    v=np.asarray(x,dtype=float)
    if v.shape!=(3,) or not np.isfinite(v).all():
        raise ConstraintConflict("Cartesian observations must be finite length-three vectors")
    return v


def solve_observations(raw, components, g):
    n=len(raw.elements)
    A, B = [], []
    owner={v:i for i,group in enumerate(components) for v in group}

    def node(i):
        if type(i) is not int or not 0<=i<n:
            raise ConstraintConflict("Constraint refers to an unknown original node")
        return i

    def difference(u,v,t):
        row=np.zeros(n+3,dtype=float)
        row[node(u)]-=1
        row[node(v)]+=1
        if len(t)!=3 or not all(type(q) is int for q in t):
            raise ConstraintConflict("Periodic images must be three integers")
        row[n:]=t
        return row

    def at(u):
        return np.eye(n+3)[node(u)]

    def add(row, right):
        A.append(row)
        B.append(vector(right))

    for j, y in g.edge_vectors.items():
        if type(j) is not int or not 0<=j<len(raw.edges):
            raise ConstraintConflict("Unknown original edge slot")
        u,v,*t=raw.edges[j]
        add(difference(u,v,t), y)
    if g.cell is not None:
        cell=np.asarray(g.cell,dtype=float)
        if cell.shape!=(3,3) or not np.isfinite(cell).all() or np.linalg.det(cell)<=1e-10:
            raise ConstraintConflict("Shared cell must be finite, right-handed and nonsingular")
        for j, y in enumerate(cell):
            add(np.eye(n+3)[n+j],y)
    for u, y in g.anchors.items():
        add(at(u),y)
    for u,v,t,y in g.offsets:
        add(difference(u,v,t), y)
    origin = None if g.anchors else components[0][0]
    if origin is not None:
        add(at(origin),[0,0,0])
    dist=[]
    for u,v,t,ds in g.distances:
        ds=float(ds)
        if not np.isfinite(ds) or ds<0:
            raise ConstraintConflict("Distances must be finite and nonnegative")
        dist.append((u,v,list(t),ds,difference(u,v,t)))

    def solve():
        a=np.asarray(A)
        b=np.asarray(B)
        u,s,vt=np.linalg.svd(a,full_matrices=True)
        tol=max(a.shape)*np.finfo(float).eps*s[0]
        rank=int(np.sum(s>tol))
        N=vt[rank:].T
        X=vt[:rank].T @ ((u[:,:rank].T @ b) / s[:rank,None])
        bound=1e-9*max(1.,float(np.max(np.abs(b))))
        residual=float(np.max(np.abs(a @ X-b)))
        if residual > bound:
            raise ConstraintConflict(f"Incompatible linear observations, residual {residual:.8g} Å")
        return X,N,rank,tol,bound,residual

    def supported_spheres(root, component_id, X, fixed):
        centers, lengths = [], []
        for u,v,t,r,_ in dist:
            if owner[v]==component_id and fixed(at(u)):
                centers.append(X[u]-(X[v]-X[root])-np.asarray(t) @ X[-3:])
            elif owner[u]==component_id and fixed(at(v)):
                centers.append(X[v]-(X[u]-X[root])+np.asarray(t) @ X[-3:])
            else:
                continue
            lengths.append(r)
        return centers,lengths

    certificates=[]
    for _ in components:
        X,N,rank,tol,bound,residual=solve()
        def fixed(row):
            return np.linalg.norm(row @ N)<=10*max(1,n)*np.finfo(float).eps*max(1.,np.linalg.norm(row))
        if not all(fixed(e) for e in np.eye(n+3)[n:]):
            break
        progress=False
        for i, group in enumerate(components):
            root=group[0]
            if fixed(at(root)) or not all(fixed(at(v)-at(root)) for v in group):
                continue
            centers,lengths=supported_spheres(root,i,X,fixed)
            if len(centers)<4:
                continue
            c=np.asarray(centers)
            d=np.asarray(lengths)
            L=2*(c[1:]-c[0])
            if np.linalg.matrix_rank(L)!=3:
                continue
            right=np.sum(c[1:]**2,axis=1)-np.sum(c[0]**2)+d[0]**2-d[1:]**2
            q=np.linalg.lstsq(L,right,rcond=None)[0]
            errors=np.abs(np.linalg.norm(q-c,axis=1)-d)
            maximum=float(errors.max())
            if maximum>1e-9*max(1.,float(d.max()),float(np.linalg.norm(c,axis=1).max())):
                raise ConstraintConflict("Cross-component sphere constraints are inconsistent")
            add(at(root),q)
            certificates.append(dict(component=i,root=root,rank=3,sphere_count=len(c),max_residual_A=maximum))
            progress=True
        if not progress:
            break

    X,N,rank,tol,bound,residual=solve()
    def projection(row):
        return row @ N
    threshold=10*max(1,n)*np.finfo(float).eps
    def fixed(row):
        return np.linalg.norm(projection(row))<=threshold*max(1.,np.linalg.norm(row))
    reference=components[0][0]
    projections=np.asarray([projection(at(c[0])-at(reference)) for c in components[1:]]).reshape(len(components)-1,N.shape[1])
    rrank=int(np.sum(np.linalg.svd(projections,compute_uv=False)>threshold)) if projections.size else 0
    unresolved=[]
    for u,v,t,d,row in dist:
        if fixed(row):
            discrepancy=abs(float(np.linalg.norm(row @ X))-d)
            if discrepancy>max(bound, 1e-9*max(1.,d)):
                raise ConstraintConflict("Fixed geometry violates a cross-component distance")
        else:
            unresolved.append([u,v,t,d])
    identified_cell=all(fixed(e) for e in np.eye(n+3)[n:])
    cell=X[-3:] if identified_cell else None
    if cell is not None and np.linalg.det(cell)<=1e-10:
        raise ConstraintConflict("The uniquely implied cell is singular or inverted")
    per_component=[]
    if cell is not None and unresolved:
        for i,c in enumerate(components):
            root=c[0]
            if fixed(at(root)) or not all(fixed(at(v)-at(root)) for v in c):
                continue
            centers,lengths=supported_spheres(root,i,X,fixed)
            if centers:
                per_component.append(dict(root=root,**intersection(centers,lengths)))
    # A single independently translating rigid component is the entire remaining space.
    sphere_dim=None
    if len(per_component)==1 and len(unresolved)==per_component[0]["known_sphere_count"] and N.shape[1]==1 and rrank==1:
        sphere_dim=per_component[0]["continuous_dimension"]
    known_dim=3*rrank if sphere_dim is None else sphere_dim
    dim_semantics=("certified continuous dimension of rigid sphere intersection" if sphere_dim is not None else
                   "linear upper bound with outstanding distance equations" if unresolved else "affine identifiable dimension")
    return dict(particular_A=X.tolist(),linear_nullspace=N.tolist(),global_origin=origin,
                relative_rank_per_component=[0 if fixed(at(c[0])-at(reference)) else 3 for c in components[1:]],
                relative_dof=known_dim,relative_dof_semantics=dim_semantics,
                linear_dof=3*N.shape[1],cell_A=cell.tolist() if cell is not None else None,unresolved_distances=unresolved,
                internal_shape_identified=[all(fixed(at(v)-at(c[0])) for v in c) for c in components],
                unique=N.shape[1]==0 and not unresolved and identified_cell,
                diagnostics=dict(rank=rank,rank_tolerance=tol,residual_A=residual,residual_limit_A=bound,
                                 linear_matrix_shape=[len(A),n+3],trilateration=certificates,
                                 unresolved_rigid_spheres=per_component))


def evaluate_geometry(st, elements):
    from ase.data import covalent_radii
    from ase.neighborlist import neighbor_list
    from pymatgen.io.ase import AseAtomsAdaptor

    ase=AseAtomsAdaptor.get_atoms(st)
    radii=covalent_radii[ase.numbers]
    cut=max(float(np.min(ase.cell.lengths())+1e-4),2.4*max(radii))
    i,j,ds=neighbor_list("ijd",ase,cut,self_interaction=False)
    if not len(ds):
        raise ConstraintConflict("Periodic distances unavailable")
    close=bool((ds<.52*(radii[i]+radii[j])).any())
    condition=float(np.linalg.cond(st.lattice.matrix))
    volume=st.volume/len(st)
    same=Counter(st.species[i].symbol for i in range(len(st)))==Counter(elements)
    reasonable=bool(np.isfinite(st.frac_coords).all() and 2<=volume<=150 and condition<=30 and not close and same)
    return dict(reasonable=reasonable,cell_condition=condition,volume_per_atom=volume,
                composition_matches=same,collision=close,minimum_distance_A=float(ds.min()))
