"""Paper-formula checks and past/future perturbations in the real frozen trunk."""
import unittest

import torch
from torch.nn import functional as F

from data45 import VOCAB, batch, get
from light50 import LightMTP, terms, validate, varreg


class Math(unittest.TestCase):
    def test_first_last_same_document_by_formula(self):
        torch.manual_seed(6)
        m=torch.randn(2,6,3,requires_grad=True)
        z=torch.randn(2,6,4,3,requires_grad=True)
        valid=torch.tensor([[True]*6,[True]*3+[False]*3])
        for ds,same in (((1,2,3,4),False),((4,),False),((1,2,3,4),True)):
            actual,n=terms(z,m,valid,ds,same)
            ref=[]
            counts=[]
            for j,d in enumerate(ds):
                v=[1-F.cosine_similarity(z[b,t,j],m.detach()[b,t if same else t+d],dim=0)
                   for b,l in enumerate((6,3)) for t in range(max(0,l-d))]
                ref.append(torch.stack(v).sum())
                counts.append(len(v))
            torch.testing.assert_close(actual,torch.stack(ref))
            torch.testing.assert_close(n,torch.tensor(counts))
        actual.sum().backward()
        self.assertIsNone(m.grad)
        self.assertTrue(z.grad.abs().sum()>0)

    def test_unit_basis_examples_and_collapse(self):
        a=torch.tensor([[[1.,0],[1.,0],[1.,0]]])
        b=torch.tensor([[[1.,0],[0.,1],[-1.,0]]])
        valid=torch.ones((1,3),dtype=torch.bool)
        torch.testing.assert_close(varreg(a,valid),torch.tensor(1.))
        torch.testing.assert_close(varreg(b,valid),torch.tensor(1/3))
        loss,n=terms(a.unsqueeze(2)*7,a,valid,(1,))
        self.assertEqual(float(loss[0]),0.)
        loss,n=terms(-(a.unsqueeze(2)),a,valid,(1,))
        self.assertEqual(float(loss[0]),4.)

    def test_analytic_small_head_problem(self):
        torch.manual_seed(5)
        inp=torch.randn(1,16,8)
        target=torch.roll(inp,shifts=1,dims=1)
        head=torch.nn.Sequential(torch.nn.Linear(8,8),torch.nn.GELU(),torch.nn.Linear(8,8))
        optimizer=torch.optim.Adam(head.parameters(),lr=.03)
        mask=torch.ones((1,16),dtype=torch.bool)
        first=None
        for step in range(100):
            optimizer.zero_grad()
            loss,n=terms(head(inp).unsqueeze(2),target,mask,(1,))
            obj=(loss/n).sum()
            if first is None:
                first=float(obj.detach())
            obj.backward()
            optimizer.step()
        self.assertLess(float(obj.detach()),first*.2)


class ActualMatterGPT(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net=LightMTP("L4").eval()
        x,y,_,p,s,_=batch(get("A_val")[:2])
        cls.pack=x[:,:40],y[:,:40],p,s

    def setUp(self):
        self.net.eval()

    def test_h1_parity_future_not_available_to_student(self):
        x,y,p,s=self.pack
        m=self.net
        with torch.no_grad(),m.deployment() as baseline:
            z,q,t=m(x,p,s)
            o=x.clone()
            o[:,18:]=(o[:,18:]+1)%len(VOCAB)
            alt,qq,tt=m(o,p,s)
            self.assertTrue(torch.equal(z,baseline(x,prop=p,sym=s)[0]))
            torch.testing.assert_close(z[:,:18],alt[:,:18],atol=0.,rtol=0.)
            torch.testing.assert_close(q[:,:18],qq[:,:18],atol=0.,rtol=0.)
            self.assertFalse(torch.equal(t[:,18:],tt[:,18:]))

    def test_gradient_targets_stop_students_train(self):
        m=self.net
        m.zero_grad(set_to_none=True)
        x,y,p,s=self.pack
        raw,pred,mid=m(x,p,s)
        mid.retain_grad()
        result,count=terms(pred,mid,y.ne(-100),(1,2,3,4))
        (result/count).sum().backward()
        self.assertIsNone(mid.grad)
        self.assertIsNone(m.base.head.weight.grad)
        self.assertTrue(m.base.linear.weight.grad.norm()>0)
        self.assertTrue(m.extra[0].weight.grad.norm()>0)

    def test_equal_parameters_and_validation(self):
        other=LightMTP("L5")
        self.assertEqual(sum(p.numel() for p in other.parameters()),sum(p.numel() for p in self.net.parameters()))
        v=validate(self.net,get("A_val")[:3],torch.device("cpu"))
        self.assertGreater(v["target_effective_rank"],1.)
        self.assertLess(v["mean_direction_norm"],.95)
