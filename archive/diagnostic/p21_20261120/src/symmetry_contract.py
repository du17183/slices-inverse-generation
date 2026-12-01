"""Fractional displacements in the actual, certified site-operation subspace."""
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import linear_sum_assignment


def site_displacements(s, dataset):
    n=len(s)
    x=s.frac_coords
    labels=np.array([el.symbol for el in s.species])
    selector=np.eye(n*3).reshape(n,3,n*3)
    equations=[selector.mean(axis=0)]
    operations=zip(dataset.rotations,dataset.translations,strict=True)
    for rotation,translation in operations:
        transformed=x@rotation.T+translation
        cost=s.lattice.get_all_distances(transformed,x)
        cost[labels[:,None]!=labels[None,:]]=1e9
        i,j=linear_sum_assignment(cost)
        if cost[i,j].max()>2e-6:
            raise ValueError("S0 lacks exact species-preserving site-operation map")
        equations.append((selector[j]-rotation@selector).reshape(n*3,n*3))
    return null_space(np.vstack(equations),rcond=1e-10)
