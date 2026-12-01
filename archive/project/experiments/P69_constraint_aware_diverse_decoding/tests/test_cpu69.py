"""Small independent checks for P69 legality, scoring, search and rankers."""
import unittest
import numpy as np
import torch
from p69 import *
from partial69 import Partial,decode_graph,legality,cut,similarity,event_scores
from event43 import G
from mask30 import Masks,Prefix
from dbs69 import branch,independent_copy
from rank69 import CandidateBank


class TestCPU(unittest.TestCase):
    def test_graph_representation(self):
        g=Partial(('Si','O','O'),((0,1,(1,0,0)),(1,1,(0,1,0)),(0,1,(1,0,0)),(1,2,(0,0,0))))
        h=Partial(g.elements,tuple((v,u,tuple(-x for x in t)) for u,v,t in reversed(g.edges))).reindex([2,0,1])
        self.assertEqual(g.feature(),h.feature())
        self.assertAlmostEqual(similarity(g.feature(),h.feature()),1)
        self.assertNotEqual(g.feature(),cut(g,3).feature())
        self.assertNotEqual(g.feature(),g.add(0,1,(0,1,0)).feature())
        self.assertEqual(cut(g,2).feature(),cut(g.add(0,2,(1,1,1)),2).feature())
    def test_legal_c2_for_complete_events(self):
        manifest=read(P67/'serialization/val_tokens.json')
        ids=manifest[0]['B0']
        trial=list(legality(ids,Masks(G)))
        self.assertEqual(len(trial),len(ids)-1)
        joint=[q for _,phase,q in trial if phase=='image']
        self.assertEqual(len(joint),len(decode_graph(ids).edges))
        self.assertTrue(all(q and all(G.itos[i] in G.labels for i in q) for q in joint))
    def test_joint_matches_conditional_product(self):
        lp=np.log([.2,.3,.5])
        raw,pen=event_scores(np.log(.45),np.log(.36),lp,[0,2],[.1,.9],.75)
        np.testing.assert_allclose(np.exp(raw),.45*.36*np.array([.2,.5]))
        np.testing.assert_allclose(raw-pen,np.array([.1,.9])*.75)
        np.testing.assert_array_equal(event_scores(-.2,-.3,lp,[0,2],[.1,.9],0)[0],
                                      event_scores(-.2,-.3,lp,[0,2],[.1,.9],0)[1])
    def test_beam_groups_and_copy(self):
        q=torch.tensor([[0.,-float('inf')]])
        k=torch.tensor([[[.1,.3,-float('inf')],[.5,.4,-float('inf')]]])
        expected=branch(q,k,torch.tensor([[0.,1.,0.]]),.5)[2].tolist()
        self.assertEqual(expected,[[0,1]])
        single=torch.full((1,2,3),float('-inf'))
        single[0,0,1]=0
        score,parent,token=branch(q,single,torch.zeros(1,3),0.)
        self.assertEqual(token.tolist(),[[1,1]])
        self.assertEqual(score.isfinite().tolist(),[[True,False]])
        st=Prefix(G); duplicate=independent_copy(st)
        duplicate.covered.add(5);duplicate.words.append('x')
        self.assertEqual(st.covered,set()); self.assertEqual(st.words,[])
    def test_all_rankers(self):
        rows=[]
        for i in range(12):
            bank=i%3
            f=[float(i%2==k) for k in range(2)]
            valid=bank!=2
            rows.append(dict(i=i,slot=bank,id=str(i),target=-1.,system='cubic',geometry=[f,[1.,0.],8.+i,[.8,.6]],
                novel={'strict':True},generated_log_probability=-float(i),flags={k:valid for k in
                  ('reasonable','c2_replay_pass','parse_ok','full_reconstruction')}))
        data=CandidateBank(rows,3,'test')
        self.assertGreaterEqual(data.kernel(1.)[0]['numeric_rank'],2)
        for m in ('R0','R1','R2','R3','R4'):
            a,t=data.choose(m,evidence=True)
            self.assertEqual(len(t),2)
            self.assertEqual(a[0]%3,0);self.assertEqual(a[1]%3,1);self.assertEqual(a[2],-1)
            b,_=data.choose(m,slots=[False,True,True])
            self.assertEqual(b[0],-1)
        k=next(iter(data.groups.values()))
        k['D'][0,1]=-15
        k['D'][1,0]=-15
        with self.assertRaises(ValueError):
            data.kernel(.5)

if __name__=='__main__':unittest.main(verbosity=2)
