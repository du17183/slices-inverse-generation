"""Actual frozen-checkpoint CPU causal and parameter contract."""
from collections import Counter
import os

import torch

from data45 import BOS, EOS, START_SHA
from sequential49 import SequentialMTP, alignment, objective
from study47 import dump
from pathlib import Path


def close(a,b):
    torch.testing.assert_close(a,b,atol=2e-6,rtol=1e-6)


def run():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    torch.set_num_threads(8)
    torch.manual_seed(490042)
    sx=torch.tensor([[BOS,10,23,30,15,70,EOS],[BOS,72,61,26,81,EOS,EOS]])
    y=torch.tensor([[10,23,30,15,70,EOS,-100],[72,61,26,81,EOS,-100,-100]])
    cond=torch.tensor([[-1.],[-1.2]])
    sym=torch.eye(7)[:2]
    teacher,target=alignment(y)
    assert target.tolist()==[[23,30,15,70,EOS,-100,-100],[61,26,81,EOS,-100,-100,-100]]
    assert teacher.tolist()==[[10,23,30,15,70,0,0],[72,61,26,81,0,0,0]]
    assert alignment(torch.tensor([[EOS,4,3]]))[1].eq(-100).all()
    assert alignment(torch.tensor([[1,2,3]]))[1].tolist()==[[2,3,-100]]
    metrics={}
    controls={}
    for mode in ("M3","M4"):
        model=SequentialMTP(mode).eval()
        verify=Counter()
        with torch.no_grad():
            raw,h2,hidden=model(sx,cond,sym,teacher)
            alt=sx.clone()
            alt[:,4:]=torch.tensor([50,21,39])
            z,f,h=model(alt,cond,sym,teacher)
            close(raw[:,:4],z[:,:4])
            close(hidden[:,:4],h[:,:4])
            close(h2[:,:4],f[:,:4])
            a=torch.nn.functional.cross_entropy(raw[:,3],y[:,3]); b=torch.nn.functional.cross_entropy(z[:,3],y[:,3]); close(a,b)
            scripted=teacher.clone()
            scripted[:,3]=66
            m,aux,mhid=model(sx,cond,sym,scripted)
            assert torch.equal(m,raw) and torch.equal(mhid,hidden)
            close(aux[:,:3],h2[:,:3])
            response=float((aux[:,3]-h2[:,3]).abs().max())
            assert response>1e-4 if mode=="M3" else response==0
            with model.deployment() as core:
                assert torch.equal(core(sx,prop=cond,sym=sym)[0],raw)
            with torch.no_grad():
                zshort=model(sx[:,:4],cond,sym)
                close(zshort,raw[:,:4])
            assert not model.base.uses_flash_attn
        pars=tuple(model.named_parameters())
        values=tuple(p for _,p in pars)
        loss,h1,h2=objective(model,sx,y,cond,sym)
        g1=torch.autograd.grad(h1,values,retain_graph=True,allow_unused=True)
        g2=torch.autograd.grad(h2,values,retain_graph=True,allow_unused=True)
        gt=torch.autograd.grad(loss,values,allow_unused=True)
        for (name,p),a,b,c in zip(pars,g1,g2,gt,strict=True):
            if not name.startswith("base."):
                assert a is None
                assert b is not None
                verify["aux_only"]+=1
            else:
                verify["shared"]+=1
            assert c is not None and torch.isfinite(c).all()
            if a is not None:
                assert torch.isfinite(a).all()
            if b is not None:
                assert torch.isfinite(b).all()
            aa=a if a is not None else torch.zeros_like(p)
            bb=b if b is not None else torch.zeros_like(p)
            close(c,(aa+bb)*.5)
        d={n:(a,b) for (n,p),a,b in zip(pars,g1,g2,strict=True)}
        for name in ("base.head.weight","base.tok_emb.weight","base.linear.weight"):
            assert all(t is not None and bool(t.norm()>0) for t in d[name])
        only=torch.tensor([[10,-100,-100]])
        tot,_,l2=objective(model,sx[:1,:3],only,cond[:1],sym[:1])
        assert torch.isfinite(tot) and float(l2.detach())==0
        metrics[mode]={"parameters":sum(p.numel() for p in model.parameters()),
                       "shared_base_parameters":sum(p.numel() for p in model.base.parameters()),
                       "teacher_token_response_max":response,"parameter_groups":dict(verify)}
        controls[mode]={name:p.detach().clone() for name,p in model.named_parameters() if not name.startswith("base.") and name!="constant"}
        del model,d,g1,g2,gt,pars,values
    assert controls["M3"].keys()==controls["M4"].keys()
    assert all(torch.equal(p,controls["M4"][n]) for n,p in controls["M3"].items())
    assert metrics["M4"]["parameters"]-metrics["M3"]["parameters"]==512
    assert not torch.cuda.is_initialized()
    path=Path(__file__).resolve().parents[1]
    dump(path/"data/causal_contract.json",{"status":"PASS","model_sha":START_SHA,"arms":metrics,
         "checked":["shift","first EOS","truncated boundary","causal H1","causal H2","fixed-label NLL",
         "teacher sensitivity","M4 teacher invariance","H1-only deployment parity","loss gradient linearity",
         "shared/exclusive gradients","finite masked tail","common auxiliary initialization"]})


if __name__=="__main__":
    run()
