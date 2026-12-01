"""Counterfactual equations only. All latent distances/anchors are explicitly synthetic."""
from collections import Counter
import numpy as np

from common102 import *


def diagnostic(A,b):
    singular=np.linalg.svd(A,compute_uv=False) if len(A) else []
    r=int(np.linalg.matrix_rank(A)) if len(A) else 0
    q=np.linalg.lstsq(A,b,rcond=None)[0] if len(A) else np.zeros(A.shape[1])
    res=float(np.max(np.abs(A@q-b),initial=0.))
    return dict(rank=r,free=A.shape[1]-r,residual=res,smallest_nonzero_s=float(singular[r-1]) if r else None,
                inconsistent=res>1e-9*max(1.,float(np.max(np.abs(b),initial=0.))))


def simulations(groups):
    n=sum(map(len,groups))
    k=len(groups)
    width=3*(n+3)
    gauge=np.eye(width)[:3]
    # Choose synthetic internal displacements, then use an independent cell and root anchors.
    # Use the minimum set of (n-k) internal relative-vector observations.
    offset=[3*g[0] for g in groups]
    internal=[]
    for g,root in zip(groups,offset,strict=True):
        for v in g[1:]:
            internal.append(np.eye(width)[3*v:3*v+3]-np.eye(width)[root:root+3])
    known=np.vstack([gauge,np.eye(width)[3*n:],*internal])
    p=np.linspace(.17,4.3,width)
    p[:3]=0
    p[3*n:]=np.diag([8.,9.,10.]).ravel()
    with_anchors=np.vstack([known,*[np.eye(width)[s:s+3] for s in offset[1:]]])
    inconsistent=np.vstack([with_anchors,with_anchors[-1]])
    bad=inconsistent@p
    bad[-1]+=.1
    # The mirror pair resides in a fixed frame set by three noncollinear centers.
    centers=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    q=np.array([.23,.36,.65])
    mirrored=q*np.array([1,1,-1])
    radius=np.linalg.norm(q-centers,axis=1)
    variants=[]
    for count in (1,2,3,4):
        c=centers[:count]
        J=2*(q-c)
        jd=diagnostic(J,np.zeros(len(J)))
        assert jd["rank"]==min(count,3)
        radical=2*(c[1:]-c[0])
        right=(c[1:]**2).sum(1)-(c[0]**2).sum()+radius[0]**2-radius[1:count]**2
        sd=diagnostic(radical,right)
        variants.append(dict(point_count=count,local=jd,sphere_difference=sd,
                     mirror_same=bool(np.allclose(np.linalg.norm(mirrored-c,axis=1),radius[:count],atol=1e-12,rtol=0)),
                     global_solution_known=1 if count==4 else 2 if count==3 else "CONTINUUM"))
    stages=dict(graph_only=diagnostic(gauge,gauge@p),synthetic_known_cell_and_internal=diagnostic(known,known@p),
                synthetic_with_anchors=diagnostic(with_anchors,with_anchors@p),
                synthetic_conflict=diagnostic(inconsistent,bad),sphere_observations_single_free_component=variants)
    assert stages["synthetic_known_cell_and_internal"]["free"]==3*(k-1) and stages["synthetic_with_anchors"]["free"]==0
    assert stages["synthetic_conflict"]["inconsistent"] and variants[2]["mirror_same"] and not variants[3]["mirror_same"]
    return stages


def invariance():
    from periodic_graph_analysis import graph_features,chronological
    elements=("Na","Cl","Na","Cl")
    edges=[(0,0,1,0,0),(0,1,0,0,0),(0,1,0,1,0),(0,1,0,0,1),(2,3,0,0,0),
           (2,3,1,0,0),(2,3,0,1,0),(2,3,0,0,1),(1,2,0,0,0)]
    # Includes node permutation, reversing all directed slots, integer switching and an unimodular shear.
    p=[3,1,0,2]
    ss=np.array([[0,1,1],[3,0,0],[1,-2,0],[1,1,1]])
    U=np.array([[1,1,0],[0,1,0],[0,0,1]])
    new_elements=tuple(elements[i] for i in np.argsort(p))
    new_edges=[(p[v],p[u],*(-(EMAIL_REDACTED(t)+ss[v]-ss[u])).tolist()) for u,v,*t in edges[::-1]]
    fields=("k","incidence_rank","finite_lift","lift_count","global_cycle_voltage_rank","gauge_fixed_relative_dof","observation_dof")
    a,b=graph_features(elements,edges),graph_features(new_elements,new_edges)
    assert all(a[x]==b[x] for x in fields)
    sequence=chronological(elements,edges)
    assert sequence["first_connected_edge"]==len(edges)
    finite_index_two=graph_features(("Na",),[(0,0,2,0,0),(0,0,0,1,0),(0,0,0,0,1)])
    rank_two=graph_features(("Na",),[(0,0,1,0,1),(0,0,0,1,1)])
    assert finite_index_two["lift_count"]==2 and rank_two["axes"]==3 and rank_two["lift_count"] is None
    return dict(invariants={k:a[k] for k in fields},chronological=sequence,
          rank3_index2=finite_index_two,axis3_rank2=rank_two)


def main():
    families=rows(R/"P102_disconnected_graph_identifiability.csv")
    representatives={}
    for r in sorted(families,key=lambda q:digest(q["sample_id"])):
        representatives.setdefault(r["k"],r)
    results=[dict(sample_id=r["sample_id"],geometry="synthetic, using archived component membership only",n=int(r["n"]),k=int(r["k"]),
                  evidence=simulations(json.loads(r["components"]))) for r in representatives.values()]
    write(D/"P102_counterfactual_geometry.json",dict(results=results,invariance=invariance(),constructed_CIFs=0))
    print("PASS synthetic counterfactuals",len(results),flush=True)


if __name__=="__main__":
    main()
