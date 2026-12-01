"""Focused CPU checks for the new parameterizations, PBC and objective adapter."""
import unittest

import numpy as np
from pymatgen.core import Lattice, Structure

from adjacency import SoftAdjacency, TOLS, graph, invariance_control, scales, threshold
from geometry_common import F,I, detect, gram, nearest_metric, revised
from geometry_fit import arrays_close, make_reduced, make_reprojected, orbit_constraints, orbit_inputs, optimize


class GeometryContract(unittest.TestCase):
    def test_lattice_metrics(self):
        expected = [
            ("cubic", Lattice.cubic(6.)),
            ("tetragonal", Lattice.tetragonal(6.,8.)),
            ("orthorhombic", Lattice.orthorhombic(6.,7.,8.)),
            ("hexagonal", Lattice.hexagonal(6.,8.)),
            ("trigonal", Lattice.rhombohedral(6.,67.)),
            ("trigonal", Lattice.hexagonal(6.,8.)),
            ("monoclinic", Lattice.monoclinic(6.,7.,8.,110.)),
            ("triclinic", Lattice.from_parameters(6.,7.,8.,83.,99.,71.)),
        ]
        for system,lattice in expected:
            with self.subTest(system=system):
                self.assertLess(nearest_metric(lattice.metric_tensor,system)[0],1e-9)

    def test_primitive_cubic(self):
        for change in F,I:
            gd=change @ (36.*np.eye(3)) @ change.T
            err,_,gp,*_=nearest_metric(gd,"cubic")
            self.assertLess(err,1e-9)
            np.testing.assert_allclose(gp,gd,atol=1e-9)

    def test_metric_not_all_crystal_symmetry(self):
        s=Structure(Lattice.cubic(4.), ["Na","Cl","O"],[(0,0,0),(.31,.42,.53),(.17,.19,.29)])
        self.assertEqual(nearest_metric(gram(s),"cubic")[0],0.)
        self.assertNotEqual(detect(s,.01)["system"],"cubic")

    def test_native_periodic_weights_and_invariance(self):
        s=Structure(Lattice.cubic(4.),["Na","Cl"],[(0,0,0),(.5,.5,.5)])
        radii, neighbors=scales(s)
        for t in TOLS:
            predicted={e for e,d in neighbors.items() if d<10. and d<threshold(max(radii[e[0]],radii[e[1]]),t)}
            self.assertEqual(predicted,set(graph(s,t).edges))
        self.assertEqual(invariance_control(s,graph(s,.20)),("EQUIVALENT","EQUIVALENT"))

    def test_no_hidden_soft_changes_at_zero(self):
        s=Structure(Lattice.cubic(4.),["Na","Cl"],[(0,0,0),(.5,.5,.5)])
        expected=graph(s,.20)
        self.assertEqual(SoftAdjacency(s,expected,0.)(s.frac_coords,s.lattice.matrix),0.)
        a=SoftAdjacency(s,expected,1.)
        self.assertEqual(len(a.target),len(set(expected.edges)))
        self.assertFalse(set(a.target)&set(a.nonedge))
        self.assertTrue(np.isfinite(a(s.frac_coords,s.lattice.matrix)))

    def test_site_orbit_projection_preserves_space_group(self):
        s=Structure(Lattice.cubic(4.),["Na","Cl"],[(0,0,0),(.5,.5,.5)])
        dataset,tolerance=orbit_inputs(s,"cubic",221)
        self.assertIsNotNone(dataset)
        self.assertEqual(tolerance,.01)

        class SiteAdapter:
            @staticmethod
            def coordinates(cocycle):
                return np.vstack((np.zeros(3),2.*cocycle))

        start=np.array([[.251,.249,.25]])
        q,kernel,shift=orbit_constraints(SiteAdapter(),s,dataset,start)
        np.testing.assert_allclose(q,[.25,.25,.25],atol=5e-12)
        self.assertEqual(kernel.shape,(3,0))
        self.assertGreater(shift,0.)
        self.assertEqual(detect(revised(gram(s),s.species,SiteAdapter.coordinates(q.reshape(-1,3))),.01)["group"],221)

    def test_projected_native_bounds_are_ordered(self):
        from types import SimpleNamespace
        from slices.core import SLICES

        s=Structure(Lattice.cubic(4.),["Na","Cl"],[(0,0,0),(.5,.5,.5)])
        fit=SimpleNamespace(start=np.zeros(4),converter=lambda x:(gram(s),np.full((1,3),.25)),
                            decoder=SimpleNamespace(initialize_x_bounds=SLICES.initialize_x_bounds))
        _,start,bounds,_,scope=make_reprojected(fit,s,"cubic",1)
        self.assertEqual(scope,"metric_only")
        self.assertEqual(len(bounds),len(start))
        self.assertTrue(all(low <= x <= high for x,(low,high) in zip(start,bounds,strict=True)))

    def test_objective_adapter_restores_native_method(self):
        from types import SimpleNamespace

        class FakeFit:
            args=()
            kwargs=dict(approx_grad=True,bounds=[(-1.,1.)],maxiter=50)
            decoder=SimpleNamespace()

            def objective(self,x):
                metric,c=self.decoder.convert_params(x)
                return (c[0,0]-.2)**2

            @staticmethod
            def structure(metric,c):
                return c

        fit=FakeFit()
        converter=lambda z:(np.eye(3),np.array([[z[0],0.,0.]]))
        final,summary=optimize(fit,converter,np.zeros(1),[(-1.,1.)])
        self.assertAlmostEqual(final[0,0],.2,places=6)
        self.assertTrue(summary["convergence"])
        self.assertFalse(hasattr(fit.decoder,"convert_params"))

    def test_coordinate_metric_uses_row_lattice(self):
        g=np.array([[10.,-2.,1.],[-2.,12.,-.2],[1.,-.2,14.]])
        s=revised(g,["Si"],[[.1,.2,.3]])
        np.testing.assert_allclose(gram(s),g,rtol=0,atol=2e-14)
        self.assertTrue(arrays_close(s,s.copy()))


if __name__=="__main__":
    unittest.main()
