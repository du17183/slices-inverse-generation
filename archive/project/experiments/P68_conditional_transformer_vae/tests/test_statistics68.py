"""Fixtures for failed rows, duplicate IDs, and supported/unsupported strata."""
import argparse
import unittest
import numpy as np
from stats68 import bootstrap, classes, strata


def r(i,formula,duplicate=None,reason=True):
    s=(i+1)/40.
    return dict(i=i,group=i//2,target=-1.,system='cubic',formula=formula,assoc=[] if duplicate is None else [duplicate],
                hit=reason,novel=dict(strict=True,old=True,expanded=True) if reason else {},
                geometry=[[s,1-s],[0.,1.],8.+i,[0.,1.]] if reason else None,
                flags={x:reason for x in ('reasonable','parse_ok','full_reconstruction','syntax_valid','c2_replay_pass')})

class Statistics(unittest.TestCase):
    def test_groups_and_failure(self):
        data=[r(0,'X'),r(1,'X',0),r(2,'Y',reason=False),r(3,'Z')]
        bs,ix=bootstrap(2,data,100)
        n,reps=classes(data,bs,ix)
        self.assertEqual(int(n['unique'][0]),2)
        self.assertEqual(int(n['reasonable'][0]),3)
        self.assertTrue((n['requests']==4).all())
        self.assertTrue((reps[:,0]==(bs[:,0]>0)).all())
        self.assertTrue((reps[:,1]==False).all())
    def test_strata_recompute_and_missing(self):
        a=[r(i,'X' if i<4 else 'Y') for i in range(8)]
        w,ix=bootstrap(12,a,100)
        reps=classes(a,w,ix)[1]
        ret=strata(a,reps,a,reps)
        self.assertEqual(ret['delta'],0)
        self.assertEqual(ret['count'],2)
        self.assertEqual(ret['valid_bootstraps'],0)
        b=[dict(x,system='trigonal') for x in a]
        self.assertEqual(strata(a,reps,b,reps)['count'],0)

if __name__=='__main__':unittest.main(verbosity=2)
