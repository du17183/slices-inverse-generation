import importlib.util
import unittest

import numpy as np
import torch
import torch.nn.functional as F

from data45 import VOCAB, batch, get
from study50 import HERE
from top50 import TOP, listnet, pad_targets, probabilities, proximities


def source(name):
    path = HERE / "TOP/source/token-order-prediction" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Objective(unittest.TestCase):
    def test_exhaustive_shifted_window(self):
        rng = np.random.default_rng(50)
        for width in (1, 4, 8, 4096):
            for seq in ([-100], [1, 2, 2, 0, -100], rng.integers(0, 13, 100)):
                a = proximities(seq, 15, width)
                b = np.full_like(a, -np.inf)
                for t, _ in enumerate(seq):
                    for offset, token in enumerate(seq[t:t+width]):
                        if 0 <= token < 15 and b[t, token] == -np.inf:
                            b[t, token] = width - offset
                np.testing.assert_array_equal(a,b)

    def test_author_naive_interior(self):
        seq = torch.tensor([[3, 2, 3, 8, 1, 3, 3, 3, -100]])
        code = source("seq_to_top_naive")
        fast = proximities(seq[0].tolist(), 10, 4)[:5]
        ref = code.seq_to_top(seq, 10, 4)[0]
        # Public naive uses <=4 and a sentinel which is one position beyond the sequence.
        torch.testing.assert_close(torch.from_numpy(fast), ref.masked_fill(ref==0, -torch.inf))

    def test_author_loss_and_gradient(self):
        y = pad_targets([proximities([1, 2, 1], 8, 4)], 3)
        z = torch.randn_like(y, dtype=torch.float64, requires_grad=True)
        ref = source("listnet_loss").list_net_loss(z.float(), y.float())
        actual = listnet(z,y)
        torch.testing.assert_close(ref, actual)
        torch.testing.assert_close(torch.autograd.grad(actual,z)[0],torch.autograd.grad(ref,z)[0])

    def test_padding_and_empty(self):
        y = pad_targets([proximities([1,2,1], 5, 4)], 6)
        p = probabilities(y)
        torch.testing.assert_close(p.sum(-1), torch.tensor([[1.,1.,1.,0.,0.,0.]]))
        z=torch.randn_like(y, requires_grad=True)
        listnet(z,y).backward()
        self.assertEqual(torch.count_nonzero(z.grad[:,3:]),0)
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertEqual(float(listnet(z,y.fill_(-torch.inf))),0.)

    def test_bf16_fn_support(self):
        y=pad_targets([proximities([0,1], 8,4096)],4)
        q=probabilities(y)
        self.assertEqual(float(q[0,0,0]),.5)
        self.assertEqual(float(q[0,0,1]),.5)
        self.assertTrue(torch.isfinite(listnet(torch.randn(y.shape,dtype=torch.bfloat16),y)))


class MatterGPT(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m=TOP().eval()
        cls.x,cls.y,_,cls.p,cls.s,_=batch(get("A_val")[:2])

    def test_h1_and_causal_suffix(self):
        with torch.no_grad(), self.m.deployment() as base:
            x=self.x[:,:35]
            z,q=self.m(x,self.p,self.s)
            self.assertTrue(torch.equal(base(x,prop=self.p,sym=self.s)[0],z))
            alternate=x.clone()
            alternate[:,18:]=(alternate[:,18:]+1)%len(VOCAB)
            z2,q2=self.m(alternate,self.p,self.s)
            torch.testing.assert_close(z[:,:18],z2[:,:18],atol=1e-6,rtol=0.)
            torch.testing.assert_close(q[:,:18],q2[:,:18],atol=1e-6,rtol=0.)

    def test_gradient_into_trunk_and_independent_head(self):
        self.m.zero_grad()
        x=self.x[:1,:20]
        y=self.y[:1,:20]
        t=pad_targets([proximities(self.y[0].tolist(),len(VOCAB),4096)[:20]],20)
        z,q=self.m(x,self.p[:1],self.s[:1])
        loss=listnet(q,t)
        loss.backward()
        self.assertGreater(float(self.m.extra.weight.grad.norm()),0.)
        self.assertIsNone(self.m.base.head.weight.grad)
        self.assertTrue(any(p.grad is not None and p.grad.norm()>0 for p in self.m.base.parameters()))
        self.m.zero_grad()
        z,_=self.m(x,self.p[:1],self.s[:1])
        F.cross_entropy(z.transpose(1,2),y).backward()
        self.assertIsNone(self.m.extra.weight.grad)
