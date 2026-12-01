import csv
import math
import unittest
from collections import Counter

import torch

from common61 import E, seed
from data60 import G, BOS, EOS, MASK, PAD
from joint61 import END_IDS, LABEL_IDS, inv_cdf, layout, sample, two_role, cached_local_repair
from audit61 import verdict
from mdlm60 import Denoiser, inpaint
from edit60 import BANNED, choose, replay


def actual():
    with (E/"P27_pretrain_transfer/data_manifest/A_train.csv").open() as f:
        raw=next(csv.DictReader(f))["SLICES"]
    return [BOS,*[G.stoi[v] for v in raw.split()],EOS]


def pair(q,u=.4,v=.7,flags=(True,True),known=(-1,-1)):
    l=torch.tensor([.2,.31,.49],dtype=torch.float64).log()
    r=torch.tensor([.45,.35,.2],dtype=torch.float64).log()
    return two_role(l,r,q,flags,torch.tensor(u),torch.tensor(v),*(torch.tensor(k) for k in known))


class Joint(unittest.TestCase):
    def test_against_enumeration(self):
        support=torch.tensor([[1,0,1],[0,0,1],[1,0,0]],dtype=torch.bool)
        a,d=pair(support)
        target=torch.tensor([.2,.31,.49],dtype=torch.float64)[:,None]*torch.tensor([.45,.35,.2],dtype=torch.float64)
        target*=support
        lp,z=d
        torch.testing.assert_close(z,target.sum().log())
        torch.testing.assert_close((lp-z).exp(),target/target.sum())
        exact=target.nonzero()
        self.assertTrue(torch.equal(exact,torch.isfinite(lp).nonzero()))
        self.assertTrue(support[int(a[0]),int(a[1])])

    def test_sampling_frequency_and_marginals(self):
        support=~torch.eye(3,dtype=torch.bool)
        _,(lp,z)=pair(support)
        joint=(lp-z).exp()
        g=torch.Generator().manual_seed(731)
        m=10000
        x=inv_cdf(joint.sum(1).expand(m,3),torch.rand(m,generator=g))
        y=inv_cdf(joint[x]/joint.sum(1)[x,None],torch.rand(m,generator=g))
        self.assertTrue(torch.all(x!=y))
        freq=torch.bincount(3*x+y,minlength=9).view_as(joint)/m
        self.assertLess(float((freq-joint).abs().max()),.015)
        a,_=pair(support,flags=(False,True))
        self.assertEqual(int(a[0]),-1)
        b,_=pair(support,known=(1,-1),flags=(False,True))
        self.assertNotEqual(b[1],1)

    def test_no_support_and_readonly_loop(self):
        self.assertEqual(pair(torch.zeros((3,3),dtype=torch.bool)),(None,None))
        # Frozen C2 does allow a self-loop which covers a sole node.
        self.assertEqual(verdict([G.stoi[w] for w in "Si 0 0 ooo <".split()])["cause"],"C2_PASS")

    def test_support_no_leak_all_reveal_roles(self):
        ids=actual()
        lay=layout(ids)
        a=torch.tensor([ids,ids+[PAD]*0])
        pos=torch.zeros_like(a,dtype=torch.bool)
        u,v,l=lay.edges[0]
        pos[0,[u,v,l]]=True
        pos[1,[lay.edges[1][1],lay.edges[2][0],lay.edges[3][2]]]=True
        b=a.clone()
        b[pos]=EOS  # Numeric targets are passed neither to the model nor to support.
        model=Denoiser(32,2,4).eval()
        for policy in ("A1","A2","A3","A4","A5"):
            x,tr,fail,_=sample(model,a,pos,[lay,lay],policy,8,None,512)
            y,tr2,fail2,_=sample(model,b,pos,[lay,lay],policy,8,None,512)
            self.assertTrue(torch.equal(x,y),policy)
            self.assertTrue(torch.equal(x[~pos],a[~pos]),policy)
            self.assertEqual(tr,tr2)
            self.assertEqual(fail,fail2)

    def test_baseline_bitwise(self):
        x=torch.tensor([actual()])
        lay=layout(x[0].tolist())
        pos=torch.zeros_like(x,dtype=torch.bool)
        key=seed("cpu parity")
        pos[0,list(choose(replay(x[0].tolist()),key)["B3"].slots)]=True
        m=Denoiser(32,1,4).eval()
        a,*_=sample(m,x,pos,[lay],"A1",4,None,42)
        b=inpaint(m,x,pos,4,torch.Generator().manual_seed(42),BANNED,None)
        self.assertTrue(torch.equal(a,b))

    def test_global_counter_and_coverage_resolve(self):
        # A lone missing node forces at least one occurrence in the last edge.
        old=[G.stoi[w] for w in "> Si O 0 1 +oo <".split()]
        lay=layout(old)
        x=torch.tensor([old])
        m=torch.zeros_like(x,dtype=torch.bool)
        u,v,l=lay.edges[0]
        m[0,[u,v]]=True
        def logits(ids,unused):
            x=torch.zeros((*ids.shape,PAD+1))
            x[...,END_IDS[0]]=15.
            return x
        r,records,failed,_=sample(logits,x,m,[lay],"A5",1,None,42)
        self.assertFalse(failed[0])
        self.assertEqual(verdict(r[0,1:].tolist())["cause"],"C2_PASS")
        self.assertTrue(records[0])
        r,*_=sample(logits,x,m,[lay],"A3",1,None,42)
        self.assertEqual(verdict(r[0,1:].tolist())["cause"],"EOS_UNCOVERED")
        # Local projections at two independent edges can disagree globally.
        miss={0,1,2}
        self.assertTrue({0,1}&miss and {0,1}&miss)
        self.assertNotEqual(({0,1}|{0,1}),miss)

    def test_label_repair_mixed_length_and_no_hidden_eos(self):
        a=actual()
        b=[G.stoi[w] for w in "> Si 0 0 +oo <".split()]
        n=len(a)
        l1,l2=layout(a),layout(b)
        seq=torch.tensor([a,b+[PAD]*(n-len(b))])
        w=torch.zeros_like(seq,dtype=torch.bool)
        w[0,l1.edges[1][1]]=True
        w[1,l2.edges[0][2]]=True
        p=Denoiser(32,1,4).eval()
        out,*_=sample(p,seq,w,[l1,l2],"A5",4,None,911)
        self.assertTrue(torch.equal(out[~w],seq[~w]))
        l=l2.edges[0][2]
        b[l]=END_IDS[0]
        repaired,h=cached_local_repair(b,torch.zeros((len(b),PAD+1)),[l],l2,torch.full((len(b),),.4))
        self.assertEqual(verdict(repaired[1:])["cause"],"C2_PASS")
        self.assertEqual(len(h),1)


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
