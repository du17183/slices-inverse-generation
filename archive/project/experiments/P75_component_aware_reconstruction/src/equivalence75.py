"""Check integral chart covariance and independent cross-component displacement."""
import numpy as np
from common75 import *
from component_reconstructor import ComponentAwareReconstructor, Observations
from regression75 import actual, oracle_observations
from synthetic74 import fixtures
from matrix74 import tuple_text


def main():
    host()
    f=next(r for r in fixtures() if r["name"]=="double6")
    p=ComponentAwareReconstructor()
    L=np.asarray(f["known_cell_A"])
    f0=np.asarray(f["truth_frac"])
    U=np.array([[0,1,0],[0,0,1],[1,0,0]])
    v=U.T  # U is an orientation-preserving integer permutation
    frac=f0@v
    edges=[(u,w,*(np.array(t)@v).tolist()) for u,w,*t in f["input_edges"]]
    g=f|dict(name="double6_oriented_chart",known_cell_A=(U@L).tolist(),truth_frac=frac.tolist(),
             input_edges=edges,slices=tuple_text(f["elements"],edges))
    before=p.reconstruct(f["slices"],sample_id="base")
    after=p.reconstruct(g["slices"],sample_id="changed_chart")
    a=oracle_observations(f,f["slices"])
    b=oracle_observations(g,g["slices"])
    assert np.allclose(list(a.edge_vectors.values()),list(b.edge_vectors.values()),atol=1e-12,rtol=0)
    assert before["graph"]["joint_smith_invariants"]==after["graph"]["joint_smith_invariants"]
    assert before["graph"]["periodic_lift_components"]==after["graph"]["periodic_lift_components"]
    assert before["family"]["cartesian_free_dim"]==after["family"]["cartesian_free_dim"]
    d=(f0[3]-f0[0])@L
    x=Observations(edge_vectors=a.edge_vectors,offsets=((0,3,(0,0,0),d),),source="independent synthetic separation")
    out=p.reconstruct(f["slices"],sample_id="fixed_relative_vector",observations=x)
    assert out["status"]=="UNIQUE_RECONSTRUCTION"
    error=actual(f,out)
    write("synthetic_tests/chart_and_cross_vector.json",dict(status="PASS",known_cell_A=g["known_cell_A"],
           oriented_chart=U.tolist(),integral_images=g["input_edges"],frac=g["truth_frac"],unchanged_arc_vectors=True,
           pooled_smith=after["graph"]["joint_smith_invariants"],coordinate_residual_A=error,
           measured_offset_A=d.tolist(),reconstruction=out))


if __name__=="__main__":main()
