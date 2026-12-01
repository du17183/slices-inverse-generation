"""Verify analytic MRT gradient, finite scores and first-EOS mask against CPU oracles."""
import sys

import torch

from io32 import BOS,DATA,EOS,STOI,VOCAB,dump
from loss31 import pack,token_lps
from risk32 import expected_risk


def main():
    s=torch.tensor([1.5, -100., -20., -5.],dtype=torch.float32,requires_grad=True)
    r=torch.tensor([0.,1.,0.,1.])
    loss,q=expected_risk(s,r,.02)
    g=torch.autograd.grad(loss,s)[0]
    oracle=.02*q*(r-loss)
    assert torch.allclose(g,oracle,atol=3e-8,rtol=1e-6)
    per=[]
    for ix in range(len(s)):
        x=s.detach().clone()
        y=x.clone()
        x[ix]+=.01
        y[ix]-=.01
        per.append(float((expected_risk(x,r,.02)[0]-expected_risk(y,r,.02)[0])/.02))
    assert torch.max(torch.abs(torch.tensor(per)-g))<5e-6
    k=[STOI["Si"],0,STOI["+oo"]]
    k[1]=STOI["0"]
    data=[dict(target_ids=[k[0],EOS],target=-1.,system="cubic"),
          dict(target_ids=[k[0],k[1],k[1],k[2],EOS],target=-.5,system="cubic")]
    x,y,p,s,m=pack(data,"cpu")
    assert x[0][0]==BOS and x.shape==y.shape==(2,5)
    z=torch.zeros((2,5,len(VOCAB)),requires_grad=True)
    lp=token_lps(z,y,m)
    assert torch.allclose(lp,-torch.log(torch.tensor(len(VOCAB)))*torch.tensor([2.,5.]))
    altered=z.detach().clone()
    altered[0,2:,EOS]=50.
    assert torch.equal(lp.detach(),token_lps(altered,y,m))
    (-lp.sum()).backward()
    assert (z.grad[0,2:]==0).all()
    dump(DATA/"mrt_gradient_mask_cpu.json",dict(passed=True,analytic_gradient=g.tolist(),finite_difference=per,
         log_sum_uses_eos=True,ignored_pad=True,no_gpu=True,torch_version=str(torch.__version__)))
    print("MRT finite difference, analytic gradient and EOS mask passed")


if __name__=="__main__":
    main()
