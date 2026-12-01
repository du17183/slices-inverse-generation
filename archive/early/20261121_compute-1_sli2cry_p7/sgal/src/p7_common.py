"""Read the sealed P6 context and evaluate unchanged v4.0.2 geometry."""
import gzip
import hashlib
import itertools
import json
import os
from pathlib import Path

import numpy as np
from pymatgen.core import Structure
from slices.core import SLICES

from geometry import GeometryObjective
from paired_optimize import arguments, projected_gradient
from periodic_distance import short_image

ROOT=Path(os.environ["P7_ROOT"])
P6=Path(os.environ["P6_ROOT"])
UPSTREAM=Path(os.environ["P6_BANK"])/"upstream"
P0=Path(os.environ["P6_P0"])
native=SLICES(relax_model="none",graph_method="econnn")


def write_json(path,value):
    with Path(path).open("x") as f:
        json.dump(value,f,allow_nan=False,indent=2)


def read_json(path):
    return json.loads(Path(path).read_text())


def jsonl(path):
    opener=gzip.open if str(path).endswith(".gz") else open
    with opener(path,"rt") as f:
        yield from map(json.loads,f)


def filehash(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(2**20),b""):
            h.update(block)
    return h.hexdigest()


def serial(x):
    if isinstance(x,np.generic):
        return x.item()
    if isinstance(x,np.ndarray):
        return x.tolist()
    raise TypeError(type(x).__name__)


def datahash(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False,default=serial).encode()).hexdigest()


class Stage2:
    def __init__(self,snapshot,structure_text=None):
        self.data=snapshot
        self.args=arguments(snapshot)
        self.model=GeometryObjective(self.args)
        self.settings={k:v for k,v in snapshot["kwargs"].items() if k not in ("args","callback","fprime","approx_grad")}
        self.lo,self.hi=np.asarray(self.settings["bounds"]).T
        self.x0=np.clip(np.asarray(snapshot["start"],dtype=float),self.lo,self.hi)
        self.elements=list(self.args[16])
        if structure_text is not None:
            native.from_SLICES(structure_text,strategy=4,fix_duplicate_edge=True)
            self.edge_indices=np.array(native.edge_indices,dtype=int,copy=True)
            if len(self.edge_indices)!=self.model.ne or list(native.atom_symbols)!=self.elements:
                raise ValueError("SLICES topology and frozen Stage 2 context identity mismatch")

    def value(self,x):
        return float(native.func(x,*self.args))

    def raw_geometry(self,x):
        args=self.args
        mt,cocycle=native.convert_params(x,args[0],args[1]-1,args[19],args[20])
        arcs=args[6]@np.concatenate((args[5],cocycle))
        coords=native.get_coordinates(arcs,args[7],args[8],args[9])
        return mt,arcs,coords

    def structure(self,x):
        mt,_,coords=self.raw_geometry(x)
        return Structure(np.linalg.cholesky(mt),self.elements,coords)

    def exact_diagnostics(self,x):
        model=self.model
        mt,arcs,coords=self.raw_geometry(x)
        structure=Structure(np.linalg.cholesky(mt),self.elements,coords)
        inter=structure.distance_matrix
        inter_min=np.where(np.eye(len(inter),dtype=bool),np.inf,inter).min()
        self_min,_=short_image(structure.lattice)
        pair=(None if not np.isfinite(inter_min) else
              [int(t) for t in np.unravel_index(np.where(np.eye(len(inter),dtype=bool),np.inf,inter).argmin(),inter.shape)])
        dots=((arcs@mt)[model.i]*arcs[model.j]).sum(axis=1)
        err=dots-model.target
        bond=model.bond
        dist_un=np.linalg.norm((coords[model.pairs[:,0]]-coords[model.pairs[:,1]])@model.scaled,axis=1)
        weight=np.sqrt(model.w[~bond])
        _,grad=model.analytic(x)
        vectors_native=np.concatenate((self.args[5],native.convert_params(x,self.args[0],self.args[1]-1,self.args[19],self.args[20])[1]))
        return {
            "value":self.value(x),"analytical_gradient_norm":float(np.linalg.norm(grad)),
            "analytic_projected_gradient":projected_gradient(x,grad,self.lo,self.hi),
            "bond_length_rms_A":float(np.sqrt(np.mean((np.sqrt(np.maximum(dots[bond],0))-
                                               np.sqrt(np.maximum(model.target[bond],0)))**2))),
            "angle_inner_product_rms_A2":float(np.sqrt(np.mean(err[~bond]**2))) if (~bond).any() else None,
            "weighted_angle_inner_product_rms_A2":float(np.sqrt(np.mean((err[~bond]*weight)**2))) if (~bond).any() else None,
            "angle_rms_degrees":angle_degrees(dots,arcs,mt,model),
            "minimum_periodic_A":float(min(inter_min,self_min)),
            "inter_site_min_A":float(inter_min) if np.isfinite(inter_min) else None,
            "minimum_pair":pair if inter_min<=self_min else None,
            "minimum_pair_species":[self.elements[i] for i in pair] if pair is not None and inter_min<=self_min else None,
            "volume_A3":float(structure.volume),"minimum_metric_eigen_A2":float(np.linalg.eigvalsh(mt)[0]),
            "fixed_periodic_linear_residual":float(np.max(np.abs(np.linalg.solve(self.args[6],arcs)-vectors_native))),
            "active_uncovered":(np.maximum(dist_un,1e-8)<model.cut).tolist(),
            "uncovered_cutoff_margin_A":(dist_un-model.cut).tolist(),
            "uncovered_clamp_margin_A":(dist_un-1e-8).tolist(),
        }


def angle_degrees(dots,arcs,mt,m):
    if m.bond.all():
        return None
    cur=np.sum((arcs@mt)*arcs,axis=1)
    goal=np.zeros(len(arcs)); goal[m.i[m.bond]]=m.target[m.bond]
    i,j=m.i[~m.bond],m.j[~m.bond]
    norm=np.sqrt(np.maximum(cur[i]*cur[j],0))
    norm_ref=np.sqrt(np.maximum(goal[i]*goal[j],0))
    valid=(norm>1e-20)&(norm_ref>1e-20)
    if not valid.any():
        return None
    a=np.arccos(np.clip(dots[~m.bond][valid]/norm[valid],-1,1))
    b=np.arccos(np.clip(m.target[~m.bond][valid]/norm_ref[valid],-1,1))
    return float(np.degrees(np.sqrt(np.mean((a-b)**2))))


def bounded_three_point(fun,x,lo,hi,relative=3e-6,base=None):
    """Independent central/inward 2nd order stencil on the unchanged native scalar."""
    grad=np.zeros_like(x)
    f0=fun(x) if base is None else base
    for i,value in enumerate(x):
        if hi[i]==lo[i]:
            continue
        h=relative*max(1.,abs(value))
        y=x.copy()
        z=x.copy()
        if value-lo[i]>=h and hi[i]-value>=h:
            y[i]=value+h
            z[i]=value-h
            grad[i]=(fun(y)-fun(z))/(y[i]-z[i])
        else:
            sign=1 if hi[i]-value>=value-lo[i] else -1
            h=min(h,(hi[i]-value)/2 if sign>0 else (value-lo[i])/2)
            y[i]=value+sign*h
            z[i]=value+sign*(2*h)
            dh=y[i]-value
            q=(z[i]-value)/dh
            grad[i]=(q*q*(fun(y)-f0)-(fun(z)-f0))/(dh*q*(q-1))
    return grad


def delta_metrics(a,b):
    d=np.asarray(a)-np.asarray(b)
    na,nb=np.linalg.norm(a),np.linalg.norm(b)
    return {"MAE":float(np.abs(d).mean()),"abs_max":float(np.abs(d).max()),
            "relative_l2":float(np.linalg.norm(d)/max(1.,nb)),
            "cosine":float(np.clip(np.dot(a,b)/(na*nb),-1,1)) if na*nb>1e-30 else None}


def segment_crosses_quadratic(r0, r1, cutoff):
    """Detect hidden in/out intersections through the extremum of ||r(alpha)||²."""
    dx=r1-r0
    aa=(dx*dx).sum(axis=1)
    bb=2*(r0*dx).sum(axis=1)
    loc=np.clip(-bb/np.where(aa>0,2*aa,1),0,1)
    n0=(r0*r0).sum(axis=1)
    n1=(r1*r1).sum(axis=1)
    nmin=((r0+loc[:,None]*dx)**2).sum(axis=1)
    rad2=cutoff**2
    return (nmin < rad2)&(np.maximum(n0,n1)>=rad2)

