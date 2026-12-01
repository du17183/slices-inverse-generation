"""Classify intersections of spheres for a rigid component with known cell."""
import numpy as np

from status_contract import ConstraintConflict


def intersection(centers,lengths):
    c=np.asarray(centers,dtype=float)
    d=np.asarray(lengths,dtype=float)
    base=c[0]
    relative=c-base
    A=2*relative[1:]
    b=np.sum(relative[1:]**2,axis=1)+d[0]**2-d[1:]**2
    u,s,vt=np.linalg.svd(A,full_matrices=True)
    tol=max(A.shape)*np.finfo(float).eps*(s[0] if s.size else 0.)
    rank=int(np.sum(s>tol))
    offset=vt[:rank].T@((u[:,:rank].T@b)/s[:rank]) if rank else np.zeros(3)
    rhs_scale=max(1.,float(np.max(np.abs(b),initial=0.)))
    if np.max(np.abs(A@offset-b),initial=0.)>1e-9*rhs_scale:
        raise ConstraintConflict("Cross-component sphere differences disagree")
    square=float(d[0]**2-np.dot(offset,offset))
    scale=max(1.,float(d[0]**2),float(np.dot(offset,offset)))
    tolerance=64*np.finfo(float).eps*scale
    if square < -tolerance:
        raise ConstraintConflict("Cross-component spheres have no intersection")
    if rank==3 and abs(square)>max(tolerance,1e-9*scale):
        raise ConstraintConflict("Unique radical-plane intersection does not satisfy the sphere")
    certified= rank<3 and square>tolerance
    return dict(difference_rank=rank,known_sphere_count=len(c),offset_center_A=(base+offset).tolist(),
                remaining_chart=vt[rank:].T.tolist(),radius_square_A2=square,roundoff_A2=tolerance,
                continuous_dimension=2-rank if certified else 0 if rank==3 else None,
                discrete_candidates=2 if certified and rank==2 else 1 if rank==3 else None)
