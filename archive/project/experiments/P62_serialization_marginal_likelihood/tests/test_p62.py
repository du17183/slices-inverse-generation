import random

import torch
import pytest

from serialize62 import dependencies, objective, optimize, traverse
from loss62 import batch_objective, complete, marginal


def test_monotonic_swap():
    r=random.Random(548)
    for _ in range(30):
        edges=[[0,0,0,0,[i],[r.randrange(5),r.randrange(5)]] for i in range(14)]
        n,_=dependencies(edges)
        for a in ('BFS','DFS'):
            orig=traverse(n,edges,a)
            new,swaps,proposals=optimize(orig,n)
            assert sorted(new)==sorted(orig)
            assert objective(new,n)[0]<=objective(orig,n)[0]
            assert swaps<=proposals<=8*(len(edges)-1)


def test_probability_grad_extremes():
    x=torch.tensor([[10000.,10005.],[234.,234.],[17.,19.]],dtype=torch.float64,requires_grad=True)
    valid=torch.tensor([True,True,False])
    for tau in [None,1.,8.,1e5]:
        loss,weights=marginal(x,valid,tau)
        grad=torch.autograd.grad(loss.sum(),x)[0]
        torch.testing.assert_close(grad,weights)
        assert loss[1]==234. and loss[2]==18.
    assert abs(float(marginal(x,valid,1e5)[0][0].detach())-10002.5)<1e-4
    expected=10000.+torch.log(torch.tensor(2.))-torch.log1p(torch.exp(torch.tensor(-5.)))
    assert abs(float(marginal(x,valid,1.)[0][0].detach())-float(expected))<5e-4


def test_eos_pad_and_superbatch():
    torch.manual_seed(17)
    logits=torch.randn(4,3,5,requires_grad=True)
    labels=torch.tensor([[0,3,-100],[1,2,3],[2,3,-100],[1,2,3]])
    full,nll=complete(logits,labels)
    assert (nll[labels==-100]==0).all() and (nll[labels==3]>0).all()
    lengths=labels.ne(-100).sum(-1).reshape(2,2)
    distinct=torch.tensor([True,True])
    grouped=full.reshape(2,2)
    big=batch_objective(grouped,lengths,distinct,1.)
    den=lengths.float().mean(1).sum()
    small=sum(marginal(grouped[i:i+1],distinct[i:i+1],1.)[0].sum()/den for i in range(2))
    torch.testing.assert_close(torch.autograd.grad(big,logits,retain_graph=True)[0],torch.autograd.grad(small,logits)[0])


def test_duplicate_no_mass():
    x=torch.tensor([[7.,7.]])
    loss,weights=marginal(x,torch.tensor([False]),1.)
    assert loss.item()==7.
    assert torch.equal(weights,torch.tensor([[.5,.5]]))
