"""CPU mechanism checks using synthetic P1 data."""
import unittest

import numpy as np
from pymatgen.core import Lattice, Structure

from adjacency import SoftAdjacency, graph
from confidence_refinement import ConfidenceAdjacency
from edge_confidence import classify_count
from orbit_initialization import detect_orbit, project_cocycle
from p18_common import keys


class Mechanisms(unittest.TestCase):
    def setUp(self):
        self.s=Structure(Lattice.cubic(4.),["Na","Cl"],[(0,0,0),(.5,.5,.5)])
        self.g=graph(self.s,.2)

    def test_unsupported_identity_does_not_guess_operations(self):
        orbits,reason=detect_orbit(self.s,"cubic",225)
        self.assertIsNone(orbits)
        self.assertTrue(reason)

    def test_graph_aware_orbit_projection(self):
        orbit,_=detect_orbit(self.s,"cubic",221)
        self.assertIsNotNone(orbit)
        class Fake:
            def coordinates(self,c):
                return np.vstack([[0.,0.,0.],2.*c])
        x=np.array([[.255,.25,.245]])
        q,res,_=project_cocycle(Fake(),self.s,orbit,self.g,x)
        np.testing.assert_allclose(q,[[.25,.25,.25]],atol=2e-8)
        self.assertLess(res,2e-8)

    def test_uniform_edges_reproduce_old_loss(self):
        old=SoftAdjacency(self.s,self.g,.25)
        confidence=ConfidenceAdjacency(self.s,self.g,.25,{e:"stable" for e in keys(self.g)})
        x=self.s.frac_coords.copy()
        x[1,1]+=.06
        self.assertAlmostEqual(old(x,self.s.lattice.matrix),confidence(x,self.s.lattice.matrix),places=13)
        self.assertEqual(set(old.target),set(confidence.target))
        self.assertEqual(set(old.nonedge),set(confidence.nonedge))

    def test_confidence_missing_edge_is_not_removed(self):
        self.assertEqual([classify_count(i,5) for i in range(6)],["absent"]+["critical"]*4+["stable"])
        edge=next(iter(keys(self.g)))
        soft=ConfidenceAdjacency(self.s,self.g,.2,{edge:"critical"})
        self.assertIn(edge,soft.target)
        self.assertGreater(soft.weights[0].min(),0.)


if __name__=="__main__":
    unittest.main()
