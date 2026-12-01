"""CPU reference geometry paths. No learned model, force evaluator or sampling."""
import numpy as np


def symmetric_power(a, op, minimum=None):
    a=np.asarray(a,dtype=float)
    if not np.isfinite(a).all() or not np.allclose(a,a.T,atol=1e-10,rtol=1e-10):
        raise ValueError("Expected a finite symmetric matrix")
    vals,vecs=np.linalg.eigh(a)
    if minimum is not None and vals.min()<=minimum:
        raise ValueError("Lattice metric is not strictly positive definite")
    return (vecs*op(vals))@vecs.T


def affine_metric_path(a,b,t):
    """Affine-invariant SPD geodesic and its Euclidean matrix derivative."""
    root=symmetric_power(a,np.sqrt,1e-10)
    iroot=symmetric_power(a,lambda x:1/np.sqrt(x),1e-10)
    tangent=symmetric_power(iroot@b@iroot,np.log,1e-10)
    mid=symmetric_power(t*tangent,np.exp)
    value=root@mid@root
    derivative=root@(mid@tangent)@root
    return (value+value.T)/2,(derivative+derivative.T)/2


def positive_cell(gram):
    symmetric_power(gram,np.log,1e-10)  # domain/conditioning guard
    return np.linalg.cholesky(gram)


def torus_delta(start,end):
    return (np.asarray(end)-start+.5)%1-.5


def lifted_path(a,b,f0,f1,t):
    """Operate in a shared voltage gauge and fix translation by the first node."""
    g0,g1=a@a.T,b@b.T
    g,dg=affine_metric_path(g0,g1,t)
    displacement=np.asarray(f1)-f0
    displacement-=displacement[0].copy()
    return positive_cell(g), f0+t*displacement, dg, displacement
