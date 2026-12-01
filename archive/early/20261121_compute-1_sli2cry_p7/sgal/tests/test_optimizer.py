"""CPU numerical and interface tests that do not call a model or a relaxer."""
import unittest
import numpy as np

from optimizer import GeometryGuard, feasible_radius, two_loop, saddle_probe
from p7_common import bounded_three_point, projected_gradient, segment_crosses_quadratic


class MockGeometry:
    def __init__(self, fake_boundary=False):
        self.flag=fake_boundary
    def boundary(self,a,b):
        return "LJ_HARD_JUMP" if self.flag else None


class MockContext:
    lo=np.array([0.,-2.,0.])
    hi=np.array([1., 2.,1.])

def quad(x):
    return 3*x[0]**2 - x[1]**2 + x[2]**2, np.array([6*x[0],-2*x[1],2*x[2]])

class Controls(unittest.TestCase):
    def test_hidden_enter_exit(self):
        a=np.array([[-2.,0,0]])
        b=-a
        self.assertTrue(segment_crosses_quadratic(a,b,np.array([1.]))[0])

    def test_same_inside_and_outside(self):
        a=np.array([[.1,.2,0],[2.,1.,0]])
        b=np.array([[.2,.2,0],[3.,1.,0]])
        self.assertFalse(segment_crosses_quadratic(a,b,np.ones(2)).any())

    def test_boundary_at_one_end(self):
        a=np.array([[0.90,0,0]])
        b=np.array([[1.,0,0]])
        self.assertTrue(segment_crosses_quadratic(a,b,np.ones(1))[0])

    def test_stationarity(self):
        c=MockContext()
        self.assertEqual(projected_gradient(np.array([0,0,.0]),np.ones(3),c.lo,c.hi),1.0)

    def test_certified_negative_on_free_face(self):
        c=MockContext()
        x=np.array([0.,0.,.5])
        stats,v=saddle_probe(x,c,MockGeometry(),lambda z,_:quad(z),{"step_fraction":1e-4})
        self.assertEqual(stats["status"],"NEGATIVE_CURVATURE")
        self.assertAlmostEqual(stats["lambda_min"],-32.)
        self.assertAlmostEqual(v[0],0.)
        self.assertAlmostEqual(abs(v[1]),4.)
        self.assertAlmostEqual(feasible_radius(x,v,c.lo,c.hi),.5)

    def test_no_derivative_when_stencil_crosses(self):
        stats,v=saddle_probe(np.array([0.,0.,.5]),MockContext(),MockGeometry(True),lambda z,_:quad(z),{"step_fraction":1e-4})
        self.assertEqual(stats["status"],"STENCIL_CROSSES_BRANCH")
        self.assertIsNone(v)

    def test_face_without_free(self):
        c=MockContext()
        stats,_=saddle_probe(c.lo,c,MockGeometry(),lambda z,_:quad(z),{"step_fraction":1e-4})
        self.assertEqual(stats["status"],"NO_FREE_VARIABLES")

    def test_inward_three_point(self):
        c=MockContext()
        x=np.array([0.,2.,.7])
        fd=bounded_three_point(lambda y:quad(y)[0],x,c.lo,c.hi)
        np.testing.assert_allclose(fd,quad(x)[1],atol=1e-8)

    def test_damped_bfgs(self):
        g=np.array([1.,2.]); s=np.ones(2); y=np.ones(2)*2
        np.testing.assert_allclose(two_loop(g,[(s,y,1./np.dot(s,y))]),-g/2)

    def test_geom_reject_bond_and_contact(self):
        guard=GeometryGuard.__new__(GeometryGuard)
        guard.limits={"ratio_floor":.6,"bond_norm":.3,"angle_norm":.8};guard.tolerance=1e-10
        old={"ratio":.5,"bond_norm":.3,"angle_norm":.7}
        self.assertEqual(guard.accepts(old|{"ratio":.4},old),"GEOM_CONTACT_REGRESSION")
        self.assertEqual(guard.accepts(old|{"ratio":.8,"bond_norm":.4},old),"GEOM_BOND_NORM")
        self.assertFalse(guard.endpoint_valid(old))
        self.assertIsNone(guard.accepts(old|{"ratio":.55},old))


if __name__=="__main__":
    unittest.main(verbosity=2)

