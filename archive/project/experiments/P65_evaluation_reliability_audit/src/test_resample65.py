"""Regression for induced-set matching, duplicate hits, and fixed denominators."""
import unittest
import numpy as np
from resample65 import catalogue


class CatalogueTests(unittest.TestCase):
    def test_discarding_representative_reassigns_members(self):
        # 0 matches 1 and 2; 1 and 2 do not match.
        rows=[dict(id=str(i),reasonable=True,hit=i==2,assoc=[] if not i else [0],
            ref={'supervised':None},ref_unknown=[],representative='0',novel=True) for i in range(3)]
        r=catalogue(rows,np.array([[1,1,1],[0,2,1],[1,0,0]]),np.arange(3),3,'supervised')
        self.assertTrue(np.allclose(r['unique'],np.array([1,2,1])*100/3))
        self.assertTrue(np.allclose(r['joint'],np.array([1,1,0])*100/3))
        self.assertTrue(np.allclose(r['reasonable'],np.array([3,3,1])*100/3))
        frozen=catalogue(rows,np.array([[0,2,1]]),np.arange(3),3,'supervised',True)
        self.assertAlmostEqual(float(frozen['unique'][0]),100/3)

    def test_no_proxy_and_unknown_remain_in_denominator(self):
        x=dict(id='0',reasonable=True,hit=False,assoc=[],ref={'supervised':None},
               ref_unknown=['supervised'])
        y=dict(id='1',reasonable=False,hit=False,assoc=[],ref={},ref_unknown=[])
        t=catalogue([x,y],np.ones((1,2),dtype=int),np.arange(2),2,'supervised')
        self.assertEqual(float(t['reasonable'][0]),50.)
        self.assertEqual(float(t['novel'][0]),0.)


if __name__=='__main__': unittest.main(verbosity=2)
