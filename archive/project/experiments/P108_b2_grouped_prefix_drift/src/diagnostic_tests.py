import math
import unittest
import numpy as np
from scipy.special import rel_entr
from grouped_drift_objective import *
from prefix_drift_metrics import measure
from semantic_prefix_aligner import identity_support

class ObjectiveContract(unittest.TestCase):
    def test_group_center_identity_and_js(self):
        p=np.array([[.8,.2],[.3,.7]])
        midpoint=p.mean(0)
        expected=sum(rel_entr(row,midpoint).sum() for row in p)/2
        self.assertAlmostEqual(group_mean_kl(p),expected)
        alt=np.array([.7,.3])
        self.assertAlmostEqual(sum(rel_entr(row,alt).sum() for row in p)/2-expected,rel_entr(midpoint,alt).sum())

    def test_forcing_distinct_continuations_to_share_distribution(self):
        p=np.eye(2)
        self.assertAlmostEqual(group_mean_kl(p),math.log(2))
        self.assertAlmostEqual(-np.log(p.mean(0)).mean(),math.log(2))

    def test_support_requires_verified_bijection(self):
        with self.assertRaises(ValueError):identity_support((0,1),(1,2))
        with self.assertRaises(ValueError):identity_support((0,1),(1,2),{0:2,1:2})
        aligned=measure([1.,2.,0.],[0.,2.,1.],(0,1),(1,2),0,2,{0:2,1:1})
        self.assertEqual(aligned['aligned_js'],0.)
        incomparable=measure([1.,2.,0.],[0.,2.,1.],(0,1),(1,2),0,2)
        self.assertIsNone(incomparable['aligned_js'])

    def test_same_masked_distribution_different_mass(self):
        p=np.array([.45,.45,.1])
        q=np.array([.05,.05,.9])
        parts=kl_parts(p,q,[True,True,False])
        self.assertAlmostEqual(parts["legal_conditional"],0.)
        self.assertGreater(parts["legal_mass"],1.)
        self.assertAlmostEqual(sum(parts.values()),rel_entr(p,q).sum())
        self.assertEqual(measure(np.log(p),np.log(q),(0,1),(0,1),0,0)["aligned_js"],0.)

    def test_anchor_controls_temporal_change_not_within_group(self):
        p=np.array([[12.,0.],[0.,12.]])
        self.assertEqual(anchor_trust_region(p,p,["g","g"],{"g":0})["g"]["violation"],0)
        self.assertGreater(group_mean_kl(distributions(p)),.69)
        self.assertGreater(anchor_trust_region(p,p[::-1],["g","g"],{"g":0})["g"]["violation"],10.)

    def test_nonfinite_rejected(self):
        with self.assertRaises(ValueError):distributions([[np.nan,0]])
        with self.assertRaises(ValueError):measure([1.,2.],[0.,np.inf],(0,1),(0,1),0,0)

if __name__=="__main__":unittest.main(verbosity=2)
