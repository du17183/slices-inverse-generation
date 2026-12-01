"""Precision, invariance and the nonmonotonic legal-mass counterexample."""
import math
import os

import torch
from torch.nn import functional as F

from p19_common import dump
from objectives import compact_legal_ce,joint_losses,legal_ce


def compute(z,y,allowed):
    plain=F.cross_entropy(z,y,reduction="none")
    legal=legal_ce(z,y,allowed)
    logm=torch.logsumexp(z.masked_fill(~allowed,float("-inf")),dim=1)-torch.logsumexp(z,dim=1)
    return plain,legal,logm


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    torch.set_num_threads(1)
    torch.manual_seed(1919130)
    z=torch.randn(30,183,dtype=torch.float64,requires_grad=True)
    y=torch.arange(30)%20
    A=torch.zeros((30,183),dtype=torch.bool)
    for i in range(30):
        A[i,y[i]]=True
        for j in range(i%20):
            A[i,(i+j)%20]=True
    a,b,m=compute(z,y,A)
    identity=(a-b+m).abs().max().item()
    assert identity<=1e-12
    a1=torch.autograd.grad(a.mean(),z,retain_graph=True)[0]
    b1=torch.autograd.grad(b.mean(),z)[0]
    assert float(b1[~A].abs().max())==0.
    assert float(b1.sum(1).abs().max())<1.e-12
    assert float(a1[~A].abs().max())>0.
    assert float(b1[A.sum(1)==1].abs().max())==0.
    outside=torch.where(A,z.detach(),z.detach()+91)
    shifted=z.detach()+A*137
    assert torch.allclose(legal_ce(outside,y,A),b,atol=1e-13,rtol=1e-13)
    assert torch.allclose(legal_ce(shifted,y,A),b,atol=1e-13,rtol=1e-13)
    eps=1.e-6
    direction=torch.randn(z.shape,dtype=z.dtype)
    d=(legal_ce(z.detach()+eps*direction,y,A).mean()-legal_ce(z.detach()-eps*direction,y,A).mean())/(2*eps)
    fd=float((d-(b1*direction).sum()).abs())
    assert fd<1e-8
    ex=torch.tensor([[10000.,9999.,-9999.],[-10000.,-10001.,10000.]],requires_grad=True)
    labels=torch.tensor([1,0])
    masks=torch.tensor([[True,True,False],[True,True,False]])
    plain,sub,logm=compute(ex,labels,masks)
    assert torch.isfinite(plain).all() and torch.isfinite(sub).all() and torch.isfinite(logm).all()
    grad=torch.autograd.grad((plain+sub).sum(),ex)[0]
    assert torch.isfinite(grad).all()
    refused=[]
    for name,zz,yy,mm in (("empty",ex,labels,torch.zeros_like(masks)),
                         ("gold_absent",ex,torch.tensor([2,0]),masks),
                         ("nonfinite",ex.detach().masked_fill(masks,float("nan")),labels,masks),
                         ("gold_range",ex,torch.tensor([3,0]),masks)):
        try:
            legal_ce(zz,yy,mm)
        except ValueError:
            refused.append(name)
        else:
            raise AssertionError(name)
    counter=torch.tensor([[2.,0.,-.5,1.]],dtype=torch.float64,requires_grad=True)
    label=torch.tensor([2])
    permitted=torch.tensor([[True,True,True,False]])
    lc=legal_ce(counter,label,permitted)
    g=torch.autograd.grad(lc.sum(),counter)[0]
    initial_mass=(counter.softmax(-1)*permitted).sum()
    new=counter.detach()-.2*g
    new_mass=(new.softmax(-1)*permitted).sum()
    new_l=legal_ce(new,label,permitted)
    assert new_l<lc and new_mass<initial_mass
    compact=torch.arange(20)
    bits=((A[:,:20].long())*(1<<torch.arange(20))).sum(-1)
    batched=compact_legal_ce(z.detach()[None],y,bits,compact)[0]
    assert torch.equal(batched,b.detach())
    zeros=torch.zeros(1,dtype=z.dtype)
    ar=joint_losses(z[None],y,torch.zeros(30),torch.zeros_like(bits),compact,zeros,zeros)
    assert torch.equal(ar[0],a.mean()[None]) and ar[2].eq(0).all() and ar[3].eq(0).all()
    z0=joint_losses(z[None],y,torch.ones(30),bits,compact,zeros,zeros)
    assert torch.equal(z0[0],z0[1])
    assert not torch.cuda.is_initialized()
    dump("data/gradient_tests.json",dict(identity_max_error=identity,finite_difference_error=fd,
        masked_grad_max=float(b1[~A].abs().max()),legal_grad_row_sum_max=float(b1.sum(1).abs().max()),
        singleton_loss_max=float(b[A.sum(1)==1].abs().max()),refused=refused,
        zero_weight_exact=True,no_endpoint_aux_zero=True,extreme_logits_finite=True,
        pure_legal_step_counterexample={
            "logits":counter.detach()[0].tolist(),"legal_indices":[0,1,2],"gold":2,
            "initial_loss":lc.item(),"final_loss":new_l.item(),
            "initial_mass":initial_mass.item(),"final_mass":new_mass.item()}))
    print("PASS: stable masking, exact closures, finite differences, empty and invalid-case rejection, legal-mass counterexample",flush=True)


if __name__=="__main__":
    main()
