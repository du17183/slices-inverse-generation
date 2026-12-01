"""Vectorized directional EconNN diagnostic and its lagged-scale loss."""
import numpy as np
from periodic_graph_validator import edge_key

K=(1-np.log(.20))**(1/6)
CUTOFF=10.


def directional(s):
    i,j,n,d=s.get_neighbor_list(CUTOFF)
    n=np.rint(n).astype(np.int64)
    vec=(s.frac_coords[j]-s.frac_coords[i]+n)@s.lattice.matrix
    assert np.allclose(np.linalg.norm(vec,axis=1),d,atol=2e-7,rtol=0)
    nsite=len(s)
    radii=np.full(nsite,np.inf)
    np.minimum.at(radii,i,d)
    if not np.isfinite(radii).all() or radii.min()<=1e-8:
        raise ValueError("coincident sites or empty neighbor list")
    active=np.ones(nsite,dtype=bool)
    # Native first call uses the nearest distance as scale, then enters the
    # per-center loop with prev=inf, so one further update is mandatory.
    for iteration in range(10000):
        w=np.exp(1-(d/radii[i])**6)
        nxt=np.bincount(i,weights=w*d,minlength=nsite)/np.bincount(i,weights=w,minlength=nsite)
        delta=abs(nxt-radii)
        radii[active]=nxt[active]
        if iteration:
            active &= delta>1e-4
        if not active.any():
            break
    else:
        raise ValueError("MEFIR nonconvergence")
    w=np.exp(1-(d/radii[i])**6)
    keep=(d<CUTOFF)&(w>.20)
    return i,j,n,d,w,keep,radii


def key_set(i,j,n,flags):
    return {edge_key(int(a),int(b),tuple(map(int,v))) for a,b,v in zip(i[flags],j[flags],n[flags],strict=True)}


def shell(s,source,observed=None):
    i,j,n,d,_,accepted,radii=directional(s)
    dist_cut=np.minimum(CUTOFF,K*np.maximum(radii[i],radii[j]))
    local=key_set(i,j,n,accepted|(abs(d-dist_cut)<=.35))-source
    if observed is not None:
        observed.update(local)
        local=observed
    return radii,local,key_set(i,j,n,accepted)-source


class Competition:
    def __init__(self, source, nonedges, radii):
        a=sorted(source)
        b=sorted(nonedges)
        self.i,self.j,self.n=self.index(a+b)
        self.t=np.minimum(CUTOFF,K*np.maximum(radii[self.i],radii[self.j]))
        self.labels=np.r_[np.ones(len(a)),-np.ones(len(b))]
        self.scale=np.r_[np.full(len(a),1/max(len(a),1)),np.full(len(b),1/max(len(b),1))]/9.

    @staticmethod
    def index(rows):
        ar=np.array([[i,j,*n] for i,j,n in rows],dtype=int).reshape(-1,5)
        return ar[:,0],ar[:,1],ar[:,2:]

    def loss(self,x,lattice):
        c=(x[self.j]-x[self.i]+self.n)@lattice
        d=np.linalg.norm(c,axis=1)
        err=np.maximum(0.,.03-self.labels*(self.t-d))
        loss=np.dot(err*err,self.scale)
        slope=2*self.scale*err*self.labels/np.maximum(d,1e-12)
        update=(slope[:,None]*c)@lattice.T
        grad=np.zeros_like(x)
        np.add.at(grad,self.i,-update)
        np.add.at(grad,self.j,update)
        return loss,grad
