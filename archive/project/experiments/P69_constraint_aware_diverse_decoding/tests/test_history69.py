import unittest
from p69 import read,P67
from history69 import History
from partial69 import decode_graph,cut

class HistoryInvariant(unittest.TestCase):
    def test_admission_progress_and_condition(self):
        ids=read(P67/'serialization/val_tokens.json')[0]['B0']
        g=decode_graph(ids)
        s=History(lambda x,y:x==y)
        self.assertIsNone(s.penalty('A',cut(g,1)))
        params=dict(c2=True,parsed=True,recon=True,reasonable=True)
        self.assertFalse(s.append_completed('A',0,ids,'not reasonable',**(params|{'reasonable':False})))
        self.assertTrue(s.append_completed('A',1,ids,'finished',**params))
        self.assertFalse(s.append_completed('A',2,ids,'finished',**params))
        self.assertAlmostEqual(s.penalty('A',cut(g,1)),1)
        self.assertAlmostEqual(s.penalty('A',cut(g,len(g.edges))),1)
        self.assertIsNone(s.penalty('B',cut(g,1)))
        self.assertIsNone(s.penalty('A',g.add(0,1,(0,0,0))))
        self.assertEqual(s.decisions['accepted'],1)

if __name__=='__main__':unittest.main(verbosity=2)
