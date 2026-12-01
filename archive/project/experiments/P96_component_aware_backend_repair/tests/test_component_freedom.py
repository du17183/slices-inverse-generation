import unittest
import numpy as np
from graph53 import Graph
from matrix_solver import solve
from component_reconstructor import describe
from geometry_constraints import Constraints
from synthetic74 import fixtures


def fixture(name):
    f=next(a for a in fixtures() if a["name"]==name)
    raw=Graph(tuple(f["elements"]),tuple(map(tuple,f["input_edges"])))
    L=np.asarray(f["known_cell_A"])*1.35
    x=np.asarray(f["truth_frac"])@L
    observed={i:(x[v]-x[u]+t@L).tolist() for i,(u,v,*t) in enumerate(raw.edges)}
    return f,raw,L,x,observed


class RelativeFreedom(unittest.TestCase):
    def test_reuse_p75_known_geometries(self):
        for f in fixtures():
            _,raw,cell,truth,obs=fixture(f["name"])
            graph=solve(raw,np.asarray(raw.edges))
            free=describe(raw,graph,Constraints(cell=cell.tolist(),edge_vectors=obs))
            self.assertEqual(free["relative_translation_dof"],3*(len(graph["components"])-1))
            self.assertTrue(all(free["internal_shape_identified"]))
            self.assertEqual(free["cartesian_free_dof"],free["relative_translation_dof"])
            anchors={g[0]:truth[g[0]].tolist() for g in graph["components"]}
            unique=describe(raw,graph,Constraints(cell=cell.tolist(),edge_vectors=obs,anchors=anchors))
            self.assertTrue(unique["unique_observed"])
            np.testing.assert_allclose(unique["particular_A"][:-3],truth,atol=1e-10)
            moved=truth+np.array([2.,7.,1.])
            positions={g[0]:moved[g[0]].tolist() for g in graph["components"]}
            shift=describe(raw,graph,Constraints(cell=cell.tolist(),edge_vectors=obs,anchors=positions))
            np.testing.assert_allclose(np.asarray(shift["particular_A"])[:-3]-truth,[ [2.,7.,1.] for _ in truth],atol=1e-10)
            if len(graph["components"])>1:
                chart=np.zeros_like(truth)
                chart[graph["components"][1]]=cell[0]
                translations={g[0]:(truth+chart)[g[0]].tolist() for g in graph["components"]}
                same=describe(raw,graph,Constraints(cell=cell.tolist(),edge_vectors=obs,anchors=translations))
                a=(np.asarray(same["particular_A"])[:-3]-truth)@np.linalg.inv(cell)
                np.testing.assert_allclose(a,np.rint(a),atol=1e-10)
