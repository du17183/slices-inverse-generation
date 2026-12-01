"""Graph invariance and exact Objective checks against a small exhaustive case."""
from itertools import permutations
import unittest

from certify67 import nat,normalize
from nrls67 import Graph,offsets,reference_numerator,variants
from serialize62 import c2_replay
from event43 import G,BOS,EOS
from p67 import *


def fixture():
    p=Graph.parse(read(P66/'serialization/val_views.json')[0]['A0']).header
    n=[G.stoi[s] for s in ['Na','Si','O','F']]
    edges=[(2,0,'+oo'),(2,0,'-oo'),(1,1,'o+o'),(1,1,'o+o'),(2,1,'ooo'),(2,3,'oo+')]
    raw=[G.stoi[str(u)] for e in edges for u in e]
    return Graph.parse([BOS,*p,*n,*raw,EOS],audit=True)


class NRLSChecks(unittest.TestCase):
    def test_degree_matches_exhaustive_real_token_offsets(self):
        p=fixture()
        z,_,_,_,bound=variants(p,'small')
        counts=[]
        for a in permutations(range(4)):
            for order in [list(range(6)),[2,0,5,1,3,4]]:
                t,m=p.encode(a,order)
                q=Graph.parse(t,audit=True)
                true=sum(d for a in offsets(q) for _,_,_,d in a['values'])
                self.assertEqual(true,reference_numerator(p,a))
                counts.append(true)
        self.assertEqual(bound,min(counts))
        for m in ('B3','B5','DegreeSpan'):
            no,eo,_=z[m]
            self.assertEqual(reference_numerator(p,no),bound)

    def test_reverse_edge_self_loop_and_parallel_stay_exact(self):
        p=fixture()
        z,m=p.encode([3,2,1,0],list(reversed(range(6))))
        q=Graph.parse(z,audit=True)
        p.verify(q,m)
        true=nat(z,False)[2]
        self.assertEqual(true,q.directed())
        self.assertEqual(sum(true.values()),6)
        self.assertEqual(nat(z,True)[2],normalize(true))
        self.assertIsNone(c2_replay(z))

    def test_only_one_side_remap_detected(self):
        p=fixture()
        z,m=p.encode([3,2,1,0],list(range(6)))
        with self.assertRaises(ValueError):
            p.verify(p,m)
        q=Graph.parse(z,audit=True)
        p.verify(q,m)

    def test_bad_or_repeated_index_rejected(self):
        p=fixture()
        with self.assertRaises(ValueError):
            p.encode([0,1,2,2],list(range(6)))
        z,m=p.encode(list(range(4)),list(range(6)))
        z[p.edges[0][2]]=G.stoi['19']
        with self.assertRaises(ValueError):
            Graph.parse(z,audit=True)
        self.assertIsNotNone(c2_replay(z))

    def test_exposure_and_no_target_geometry_input(self):
        p=fixture()
        z,_,tr,_,_=variants(p,'small')
        self.assertEqual(z['B3'][0],z['B5'][0])
        self.assertEqual(z['B2'][1],z['B5'][1])
        self.assertTrue(all(r['raw_before']>r['raw_after'] for r in tr))
        self.assertTrue(all(len(p.encode(v[0],v[1])[0])==len(p.tokens) for v in z.values()))


if __name__=='__main__':unittest.main(verbosity=2)
