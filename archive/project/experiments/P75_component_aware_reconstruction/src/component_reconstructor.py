"""Periodic graph intake, exact component analysis and optional Cartesian observations."""

from dataclasses import dataclass,field
from pathlib import Path
import io
from contextlib import redirect_stderr,redirect_stdout
import math

import numpy as np
from pymatgen.core import Structure
from pymatgen.io.cif import CifWriter
from sympy import Matrix,ZZ
from sympy.matrices.normalforms import hermite_normal_form,smith_normal_form
from slices.core import SLICES
from common75 import digest
from matrix74 import data,graph_matrices,subgroups,spectral
from graph53 import bag


class Unsupported(ValueError):
    pass


@dataclass(frozen=True)
class Observations:
    """Cartesian vectors in Å; edge IDs refer to original oriented edge order."""

    edge_vectors: dict = field(default_factory=dict)
    cell: object = None
    anchors: dict = field(default_factory=dict)
    offsets: tuple = ()
    source: str = ""


def _vector(v):
    a=np.asarray(v,dtype=float)
    if a.shape!=(3,) or not np.isfinite(a).all():
        raise Unsupported("Expected finite Cartesian length-3 vector")
    return a


def _coords(A,C,F,B,V,components):
    arcs=np.linalg.solve(B,np.vstack((C@V,np.zeros((len(F),3)))))
    q=np.zeros((A.shape[1],3))
    residues=[]
    for g in components:
        cols=g[1:]
        used=np.any(A[:,g]!=0,axis=1)
        if cols:
            q[cols]=np.linalg.lstsq(A[used][:,cols],(arcs-V)[used],rcond=None)[0]
        residual=float(np.max(np.abs(A[:,g]@q[g]-(arcs-V)*used[:,None])))
        residues.append(residual)
    return q,arcs,residues


def linear_family(raw,components,obs):
    n=len(raw.elements)
    m=len(raw.edges)
    A=[]
    R=[]
    def push(l,x):
        A.append(l)
        R.append(_vector(x))
    for key,v in obs.edge_vectors.items():
        if not isinstance(key,int) or not 0<=key<m:
            raise Unsupported("Edge observation refers to unknown original edge")
        u,w,*t=raw.edges[key]
        row=np.zeros(n+3)
        row[u]-=1
        row[w]+=1
        row[n:]=t
        push(row,v)
    if obs.cell is not None:
        L=np.asarray(obs.cell,dtype=float)
        if L.shape!=(3,3) or not np.isfinite(L).all():
            raise Unsupported("Cell must be finite 3x3")
        for j in range(3):
            row=np.zeros(n+3)
            row[n+j]=1
            push(row,L[j])
    for v,x in obs.anchors.items():
        if not isinstance(v,int) or not 0<=v<n:
            raise Unsupported("Anchor refers to unknown node")
        row=np.zeros(n+3)
        row[v]=1
        push(row,x)
    for u,v,t,x in obs.offsets:
        if not all(isinstance(i,int) and 0<=i<n for i in (u,v)):
            raise Unsupported("Offset refers to unknown node")
        if len(t)!=3 or not all(type(k) is int for k in t):
            raise Unsupported("Offset image must have three integers")
        row=np.zeros(n+3)
        row[u]-=1
        row[v]+=1
        row[n:]=t
        push(row,x)
    if not obs.anchors:
        row=np.zeros(n+3)
        row[0]=1
        push(row,[0,0,0])
    a=np.vstack(A)
    rhs=np.vstack(R)
    u,s,v=np.linalg.svd(a,full_matrices=True)
    tol=max(a.shape)*np.finfo(np.float64).eps*s[0]
    rank=int(np.sum(s>tol))
    base=v[:rank].T@((u[:,:rank].T@rhs)/s[:rank,None])
    null=v[rank:].T
    residual=float(np.max(np.abs(a@base-rhs)))
    proj_eps=10*max(a.shape)*np.finfo(np.float64).eps
    def identifiable(row):
        return bool(np.linalg.norm(row@null)<=proj_eps*np.linalg.norm(row))
    internal=[]
    for g in components:
        rows=[]
        for j in g[1:]:
            c=np.zeros(n+3)
            c[j]=1
            c[g[0]]=-1
            rows.append(identifiable(c))
        internal.append(all(rows))
    relative=[]
    for g in components[1:]:
        c=np.zeros(n+3)
        c[g[0]]=1
        c[components[0][0]]=-1
        relative.append(identifiable(c))
    cell_id=all(identifiable(np.eye(n+3)[i]) for i in range(n,n+3))
    if not all(np.isfinite(x).all() for x in (base,null,a,rhs)):
        raise np.linalg.LinAlgError("Non-finite linear solve")
    return dict(model="R_cart and L row vectors, solution X=base+null@Y (Y has three columns)",
                coefficient=a.tolist(),rhs_A=rhs.tolist(),particular_A=base.tolist(),nullspace=null.tolist(),
                rank=rank,scalar_nullity=n+3-rank,cartesian_free_dim=3*(n+3-rank),
                rank_threshold=float(tol),singular_values=s.tolist(),
                cell_identifiable=cell_id,component_internal_identifiable=internal,
                component_relative_identifiable=relative,
                fixed_global_origin=0 if not obs.anchors else None,
                residual_A=residual,residual_limit_A=1e-9*max(1,float(np.max(np.abs(rhs)))))


class ComponentAwareReconstructor:
    """Graph-preserving interface. Forward connected graphs unchanged to a supplied legacy backend."""

    def __init__(self):
        self.parser=SLICES(relax_model="none")

    def analyse(self,text):
        raw,edges,elements,sg=data(self.parser,text)
        n=len(elements)
        _,_,comp,A,C,F,B=graph_matrices(n,edges)
        V=edges[:,2:]
        sub,lift=subgroups(comp,C,edges)
        cv=C@V
        sm=smith_normal_form(Matrix(cv.T.tolist()),domain=ZZ)
        smith=[abs(int(sm[i,i])) for i in range(min(sm.shape)) if sm[i,i]]
        basis=hermite_normal_form(Matrix(cv.T.tolist())).T.tolist()
        ind=np.zeros((n,len(comp)),dtype=int)
        for i,g in enumerate(comp):ind[g,i]=1
        assert np.all(A@ind==0)
        q,arcs,resid=_coords(A,C,F,B,V,comp)
        if max(resid)>1e-9:
            raise np.linalg.LinAlgError("Inconsistent harmonic gauge")
        return raw, dict(elements=elements,space_group=sg,raw_edges=raw.edges,
                    original_node_map=list(range(n)),normalization="frozen parser reverse/endpoints and exact dedup, raw kept",
                    original_bag=[(k,count) for k,count in sorted(bag(raw.edges).items())],
                    matrix_edges=edges.tolist(),components=comp,periodic_lift_components=lift,
                    voltage_subgroups=sub,joint_smith_invariants=smith,joint_basis=[list(map(int,r)) for r in basis],
                    joint_voltage_rank=len(smith),
                    relative_translation_dof_without_external_geometry=3*(len(comp)-1),
                    exact_scalar_rank=n-len(comp),exact_arc_rank=len(edges),
                    spectra={"incidence":spectral(A),"arc_matrix":spectral(B),"one_anchor":spectral(A[:,1:])},
                    incidence=A.tolist(),cycle=C.tolist(),cocycle=F.tolist(),arc_matrix=B.tolist(),
                    original_rhs=np.vstack((cv,np.zeros((n-1,3),int))).tolist(),
                    compatible_rhs=np.vstack((cv,np.zeros((n-len(comp),3),int))).tolist(),
                    component_indicator_nullspace=ind.tolist(),
                    harmonic_component_coordinates=q.tolist(),harmonic_arcs=arcs.tolist(),harmonic_residuals=resid,
                    internal_models=[dict(nodes=g,global_to_local={str(v):i for i,v in enumerate(g)},
                         node_count=len(g),observed_incidence_rank=len(g)-1,
                         indicator_nullspace=[1]*len(g),
                         normalized_edge_indices=[i for i,(u,v,*_) in enumerate(edges) if u in g]) for g in comp])

    def reconstruct(self,text,*,sample_id,observations=None,backend=None,seed=75, include_matrices=False):
        # A stable identity is kept even when the original parser rejects the text.
        out=dict(sample_id=sample_id,input_sha256=digest(text),cif=None)
        try:
            if not isinstance(text,str) or not text.strip():
                raise Unsupported("Missing SLICES")
            log=io.StringIO()
            old=np.random.get_state()
            with redirect_stdout(log),redirect_stderr(log):
                try:
                    np.random.seed(seed)
                    if not self.parser.check_SLICES(text,strategy=4,dupli_check=False):
                        raise Unsupported("Frozen native graph checker rejected input")
                finally:
                    np.random.set_state(old)
            raw,graph=self.analyse(text)
            compact={k:v for k,v in graph.items() if k not in
                     ("incidence","cycle","cocycle","arc_matrix","original_rhs","compatible_rhs")}
            out["graph"]=graph if include_matrices else compact
            if observations is None and len(graph["components"])==1 and backend is not None:
                out["legacy"]=backend(text,sample_id,seed)
                out["status"]=out["legacy"]["status"]
                if "error" in out["legacy"]:out["error"]=out["legacy"]["error"]
                return out
            model=linear_family(raw,graph["components"],observations or Observations())
            out["family"]=model
            out["family_id"]=digest(dict(graph=compact,model=model))
            free=model["cartesian_free_dim"]
            cell=np.array(model["particular_A"][-3:])
            if model["residual_A"]>model["residual_limit_A"]:
                return out|dict(status="INCONSISTENT_CONSTRAINTS",error="Observed Cartesian constraints disagree")
            if model["cell_identifiable"] and np.linalg.det(cell)<=1e-10:
                return out|dict(status="INCONSISTENT_CONSTRAINTS",error="Fixed cell is not positive oriented nonsingular")
            if free==0:
                r=np.array(model["particular_A"][:-3])
                structure=Structure(cell,raw.elements,r,coords_are_cartesian=True)
                out["cif"]=str(CifWriter(structure,symprec=None))
                out["status"]="UNIQUE_RECONSTRUCTION"
                return out
            out["status"]="PARAMETERIZED_RECONSTRUCTION" if len(graph["components"])>1 or observations else "UNDERDETERMINED"
            return out
        except (np.linalg.LinAlgError,ArithmeticError) as exc:
            return out|dict(status="NUMERICAL_FAILURE",error=str(exc))
        except (Unsupported,AssertionError,ValueError,KeyError,IndexError,TypeError) as exc:
            return out|dict(status="UNSUPPORTED_INPUT",error=str(exc))
