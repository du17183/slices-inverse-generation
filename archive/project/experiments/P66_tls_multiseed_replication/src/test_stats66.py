"""CPU tests for representative replacement and paired denominators."""
import unittest
import numpy as np
from stats66 import build_classes,geom_pair

class RematchTest(unittest.TestCase):
    def test_removed_rep_can_split_non_transitive_matches(self):
        rows=[dict(flags={'reasonable':True,'full_reconstruction':True},
                   hit=i==2,assoc=[] if i==0 else [0],
                   novel={'strict':True,'expanded':False,'old':True}) for i in range(3)]
        values,m=build_classes(rows,np.array([[1,1,1],[0,2,1],[1,0,0]]),np.arange(3))
        np.testing.assert_array_equal(values['unique'],[1,2,1])
        np.testing.assert_array_equal(values['novel_strict'],[1,2,1])
        np.testing.assert_array_equal(values['novel_expanded'],[0,0,0])
        np.testing.assert_array_equal(values['joint'],[1,1,0])
        np.testing.assert_array_equal(values['reasonable'],[3,3,1])

    def test_failure_stays_in_fixed_request_denominator(self):
        rows=[dict(flags={'reasonable':v,'full_reconstruction':v},hit=False,assoc=[],novel={})
              for v in (False,True)]
        q,r=build_classes(rows,np.ones((1,2),int),np.arange(2))
        self.assertEqual(int(q['reasonable'][0]),1)
        self.assertEqual(int(q['unique'][0]),0)
        self.assertFalse(np.any(r))

if __name__=='__main__':unittest.main(verbosity=2)
