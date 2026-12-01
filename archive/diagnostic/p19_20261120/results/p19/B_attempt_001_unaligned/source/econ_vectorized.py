"""CPU evaluation of native EconNN weights at all fixed thresholds per geometry."""
import numpy as np
from pymatgen.core import Structure

from p19_common import gkeys
from periodic_graph_validator import Graph,edge_key

REFERENCE=(.10,.15,.20,.25,.30)
HOLD=(.125,.175,.225,.275)
STRESS=(.075,.35)
GRID=REFERENCE+HOLD+STRESS
FIXED=GRID.index(.20)
CUTOFF=10.


def wrap(s,df):
    original=s.frac_coords+df
    gauge=np.floor(original).astype(np.int64)
    stored=original-gauge
    return Structure(s.lattice,s.species,stored),gauge


def to_gauge(i,j,shift,gauge):
    return edge_key(int(i),int(j),tuple(int(x) for x in (shift+gauge[i]-gauge[j])))


def readout(s,gauge,keep_shell=False):
    i,j,n,distances=s.get_neighbor_list(CUTOFF)
    n=np.rint(n).astype(int)
    compare=np.linalg.norm((s.frac_coords[j]-s.frac_coords[i]+n)@s.lattice.matrix,axis=1)
    if not np.allclose(distances,compare,rtol=0,atol=2e-7):
        raise ValueError("neighbor image displacement fails original coordinate reconstruction")
    radii=np.full(len(s),np.inf)
    np.minimum.at(radii,i,distances)
    if not np.isfinite(radii).all() or min(radii)<=1e-8:
        raise ValueError("coincident sites or empty neighborhood before EconNN")
    v=np.exp(1.-(distances/radii[i])**6)
    radii=np.bincount(i,weights=v*distances,minlength=len(s))/np.bincount(i,weights=v,minlength=len(s))
    # Freeze already-converged centers independently, as EconNN's scalar loop
    # does, instead of using a different global stopping condition.
    active=np.full(len(s),True)
    for _ in range(10000):
        w=np.exp(1.-(distances/radii[i])**6)
        den=np.bincount(i,weights=w,minlength=len(s))
        num=np.bincount(i,weights=w*distances,minlength=len(s))
        next_=num/den
        diff=np.abs(next_-radii)
        radii[active]=next_[active]
        active&=diff>1e-4
        if not active.any():
            break
    else:
        raise ValueError("EconNN MEFIR iteration limit")
    weights=np.exp(1.-(distances/radii[i])**6)
    mask=(weights>min(GRID))&(distances<CUTOFF)
    if keep_shell:
        radius=np.maximum(radii[i],radii[j])
        boundary=radius*(1.-np.log(.20))**(1./6.)
        mask|=(np.abs(distances-np.minimum(CUTOFF,boundary))<=.35)&(distances<CUTOFF)
    candidates={}
    for a,b,offset,d,w in zip(i[mask],j[mask],n[mask],distances[mask],weights[mask],strict=True):
        key=to_gauge(a,b,offset,gauge)
        old=candidates.get(key)
        if old is None or old[1]<w:
            candidates[key]=(float(d),float(w))
    sets=tuple({key for key,(_d,w) in candidates.items() if w>tol} for tol in GRID)
    return sets,radii,candidates


def score_distances(s,universe,radii):
    out={}
    for i,j,n in universe:
        distance=float(np.linalg.norm((s.frac_coords[j]-s.frac_coords[i]+n)@s.lattice.matrix))
        relative=distance/max(radii[i],radii[j])
        out[i,j,n]=(distance,relative)
    return out


def check_native(source,gauge,fast):
    from adjacency import graph
    for tol,known in zip(GRID,fast,strict=True):
        base=graph(source,tol)
        actual={to_gauge(i,j,np.asarray(n),gauge) for i,j,n in base.edges}
        if actual!=known:
            raise ValueError(f"native/vectorized EconNN mismatch at tol {tol:g}, edges {len(actual^known)}")
