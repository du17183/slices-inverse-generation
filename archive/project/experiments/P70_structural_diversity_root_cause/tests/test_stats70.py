import unittest
import numpy as np
from stats70 import Archive,balanced,summarize_counts

class TestStats(unittest.TestCase):
    def fixture(self):
        a=[]
        for i in range(10):
            a.append(dict(arm='C0' if i%2==0 else 'C2',formula='NaCl',task='eform',train_seed=40,
             condition='-1',system='cubic',slot=i,sample_id=str(i),n_atoms=2,group='fixed',
             geometry=[[1.,0.],[0.,1.],10.+i,[.6,.8]],matches=dict(supervised=None,external=None),reference_unresolved={'e3':0}))
        return Archive(a)
    def test_duplicate_has_no_extra_vote(self):
        z=self.fixture()
        z.A[0,2]=z.A[2,0]=True
        x=z.unique([0,2,4,4])
        self.assertEqual(x.tolist(),[0,4])
        self.assertEqual(z.scope(x)['n'],2)
    def test_balancing_and_condition_match(self):
        z=self.fixture()
        a,b=balanced(z.r,z.ids_by['C0'],z.ids_by['C2'][:-1],np.random.default_rng(5),lambda r:r['task'])
        self.assertEqual(len(a),len(b));self.assertEqual(len(a),4)
        s=z.composition_match(a,b)
        self.assertEqual(s['shared'],1)
        self.assertEqual(s['n_each'],4)
    def test_mixture_and_concentration(self):
        z=self.fixture()
        r=z.decompose(z.ids_by['C0'])
        self.assertEqual(r['same_formula']['pair_count'],10)
        self.assertEqual(r['different_formula']['pair_count'],0)
        self.assertEqual(summarize_counts([0,1,2,3])['effective'],4)
        self.assertAlmostEqual(summarize_counts([0,0,2,3])['hhi'],.375)

if __name__=='__main__':unittest.main(verbosity=2)
