"""P59 numerical checks on synthetic graphs and fixed, audited geometry."""
import json
import sys
from pathlib import Path
import unittest

import numpy as np
from scipy.integrate import solve_ivp
from pymatgen.core import Lattice, Structure
from pymatgen.io.cif import CifParser, CifWriter

from geometry_flow import affine_metric_path, lifted_path, positive_cell, torus_delta
from periodic_pair import (Graph, align_ref, enumerate_witnesses, int_det, inv_u,
                           minimum_periodic_length, restore_cif_order, vectors, witness_for, wrap_voltage)

HOME=Path(__file__).resolve().parents[1]


def graph_sample(symbols=("Na","Cl","K")):
    return Graph.from_edges(symbols, [(0,1,(0,0,0)),(0,1,(1,0,0)),(1,2,(0,0,0)),
        (0,2,(0,1,0)),(2,2,(0,0,1)),(1,1,(0,1,0))])


class P59Test(unittest.TestCase):
    def test_torus_boundary(self):
        v=torus_delta(np.array([.95,.02,-.3]),np.array([.05,.98,2.5]))
        np.testing.assert_allclose(v,[.1,-.04,-.2],atol=1e-9)
        np.testing.assert_allclose(torus_delta(np.array([1.95,-.98,1.7]),
                                                np.array([-.95,2.98,1.5])),v,atol=1e-9)

    def test_skew_lattice_minimum_image(self):
        cell=np.array([[5.,0,0],[4.8,1.,0],[0,0,5.]])
        d=np.array([.48,.49,.0])
        value=minimum_periodic_length(Lattice(cell),d)
        self.assertLess(value,np.linalg.norm((d-np.round(d))@cell)/4.)
        u=np.array([[1,2,0],[0,1,0],[0,0,1]])
        self.assertAlmostEqual(value,minimum_periodic_length(Lattice(u@cell),d@inv_u(u)),9)

    def test_edge_wrapping_integer_gauge(self):
        g=graph_sample()
        f=np.array([[-.3,.4,1.1],[1.7,-.1,.8],[.0,.25,1.6]])
        cell=np.array([[4.,0,0],[.5,4,0],[.5,.2,3.]])
        ff,wr,n=wrap_voltage(f,g)
        self.assertTrue(np.all((ff>=0)&(ff<1)))
        assert witness_for(g,wr,range(3),np.eye(3,dtype=int)) is not None
        actual={e:x for e,x in zip(wr.edges,vectors(ff,cell,wr),strict=True)}
        for (i,j,t),v in zip(g.edges,vectors(f,cell,g),strict=True):
            e=tuple(np.asarray(t)+n[j]-n[i])
            reverse=(j,i,tuple(-x for x in e))
            want=(i,j,e)
            np.testing.assert_allclose(actual[min(want,reverse)],v if want<=reverse else -v,atol=1e-9)

    def test_known_periodic_graph_witness(self):
        g=graph_sample()
        u=np.array([[1,1,0],[0,1,1],[0,0,1]])
        k=np.array([[0,0,0],[0,1,0],[-1,0,2]])
        pi=(1,2,0)
        t=Graph.from_edges([g.symbols[pi.index(i)] for i in range(3)],
             [(pi[i],pi[j],tuple(np.asarray(v)@u+k[j]-k[i])) for i,j,v in reversed(g.edges)])
        result=enumerate_witnesses(g,t)
        self.assertEqual(result.state,"COMPLETE")
        explicit=(pi,tuple(map(tuple,u)),tuple(map(tuple,k)))
        self.assertIn(explicit,result.maps)
        ref=Structure(np.eye(3)*4,["K","Na","Cl"],[[.05,.3,.4],[.2,.2,.2],[.12,.3,.4]])
        aa,ff=align_ref(ref.lattice.matrix,ref.frac_coords,explicit)
        raw=ref.frac_coords[list(pi)]
        for i,j,v in g.edges:
            want=(raw[j]-raw[i]+k[j]-k[i]+np.asarray(v)@u)@ref.lattice.matrix
            np.testing.assert_allclose((ff[j]-ff[i]+v)@aa,want,atol=1e-9)

    def test_incompatible_edges_and_basis(self):
        g=graph_sample()
        other=Graph.from_edges(g.symbols,[(i,j,tuple(np.asarray(t)*np.array([2,1,1]))) for i,j,t in g.edges])
        self.assertEqual(enumerate_witnesses(g,other).state,"NO_VOLTAGE_WITNESS")
        with self.assertRaises(ValueError):
            inv_u([[2,0,0],[0,1,0],[0,0,1]])

    def test_ambiguous_equal_element_nodes(self):
        g=Graph.from_edges(("Si","Si"),[(0,1,(0,0,0)),(0,1,(1,0,0)),(0,1,(0,1,0)),(0,1,(0,0,1)),
                                        (0,1,(-1,0,0)),(0,1,(0,-1,0)),(0,1,(0,0,-1))])
        e=enumerate_witnesses(g,g)
        self.assertEqual(e.state,"COMPLETE")
        self.assertEqual({r[0] for r in e.maps if int_det(r[1])==1},{(0,1),(1,0)})
        self.assertEqual(enumerate_witnesses(g,g,limit_witness=1).state,"CAP")

    def test_repeat_images_and_species(self):
        g=Graph.from_edges(("Na","Cl"),[(0,1,(0,0,0)),(0,1,(0,0,0)),(1,0,(0,0,0)),
                                        (0,1,(1,0,0)),(0,1,(0,1,0)),(0,1,(0,0,1))])
        self.assertEqual(len(g.edges),4)
        h=Graph.from_edges(("Na","K"),g.edges)
        self.assertEqual(enumerate_witnesses(g,h).state,"NO_EDGE_ISOMORPHISM")

    def test_low_rank_and_disconnected(self):
        g=Graph.from_edges(("H","Cl"),[(0,0,(1,0,0)),(0,1,(0,0,0))])
        self.assertEqual(enumerate_witnesses(g,g).state,"LOW_RANK")
        q=Graph.from_edges(("Si","Si"),[(0,0,(1,0,0)),(0,0,(0,1,0)),(0,0,(0,0,1)),(1,1,(1,0,0))])
        self.assertEqual(enumerate_witnesses(q,q).state,"DISCONNECTED_GAUGE")

    def test_spd_path_and_derivative(self):
        a=np.array([[9.,1.,2.],[1,14.4,.8],[2.,.8,7.5]])
        b=np.array([[8.,.5,1.],[.5,6.4,.7],[1.,.7,14.]])
        np.testing.assert_allclose(affine_metric_path(a,b,0)[0],a,atol=1e-9)
        np.testing.assert_allclose(affine_metric_path(a,b,1)[0],b,atol=1e-9)
        t=.41; eps=1e-4
        g,v=affine_metric_path(a,b,t)
        exact=(affine_metric_path(a,b,t+eps)[0]-affine_metric_path(a,b,t-eps)[0])/(2*eps)
        np.testing.assert_allclose(v,exact,rtol=3e-8,atol=1e-10)
        self.assertGreater(np.linalg.det(positive_cell(g)),0.)
        with self.assertRaises(ValueError):
            positive_cell(np.diag([1.,2.,0.]))

    def test_covariance_under_unimodular_change(self):
        a=np.diag([3.,4.,5.]);b=np.diag([7.,3.,6.])
        u=np.array([[1,2,-1],[0,1,0],[0,0,1]])
        g,v=affine_metric_path(a@a.T,b@b.T,.37)
        gp,vp=affine_metric_path(u@a@a.T@u.T,u@b@b.T@u.T,.37)
        np.testing.assert_allclose(gp,u@g@u.T,atol=1e-9)
        np.testing.assert_allclose(vp,u@v@u.T,atol=1e-9)

    def test_ode_oracle_path_math(self):
        a=np.array([[4.,0,0],[1.,3.,0],[.7,.5,3.]])
        b=np.array([[3.,0,0],[.5,4.,0],[.8,.6,5.]])
        f=np.array([[.96,.1,.2],[.1,.4,.6],[.8,.25,.93]])
        t=np.array([[.96,.1,.2],[1.03,.22,.29],[.87,.4,1.01]])
        def func(time,state):
            _,_,dg,df=lifted_path(a,b,f,t,time)
            return np.r_[dg.ravel(),df.ravel()]
        solution=solve_ivp(func,(0,1),np.r_[(a@a.T).ravel(),f.ravel()],
                           rtol=1e-12,atol=1e-13)
        assert solution.success
        end=solution.y[:,-1]
        np.testing.assert_allclose(end[:9].reshape(3,3),b@b.T,atol=1e-9)
        np.testing.assert_allclose(end[9:].reshape(3,3),t,atol=1e-9)
        np.testing.assert_allclose(lifted_path(a,b,f,t+[.03,.21,.99],1.)[1],t,atol=1e-9)

    def test_cif_roundtrip(self):
        g=graph_sample()
        a=np.array([[3.8,0.,0.],[1.,4.3,0.],[.5,.2,4.]])
        fr=np.array([[0.,.12,.3],[.92,.91,1.21],[1.112,.4,.45]])
        f,_,_=wrap_voltage(fr,g)
        st=Structure(a,g.symbols,f)
        back=CifParser.from_str(str(CifWriter(st)),frac_tolerance=0).parse_structures(primitive=False)[0]
        mapping=restore_cif_order(back,st)
        np.testing.assert_allclose(back.frac_coords[mapping],st.frac_coords,atol=1e-7)
        np.testing.assert_allclose(back.lattice.parameters,st.lattice.parameters,atol=1e-5)
        self.assertEqual(len(back),len(g.symbols))
        self.assertEqual([back[i].specie.symbol for i in mapping],list(g.symbols))


if __name__=="__main__":
    unittest.main(verbosity=2)
