"""Validate training gradients, packet parity, causality and historical weights before CUDA."""
import os
import torch

from mtp45 import loss
from data45 import batch
from model_cache import GrammarTrack
from recurrence import projection, reference
from io27 import SYSTEMS

from common import ARMS, DATA, HERE, PLAN, dump, file_hash, read, state_hash
from gasrm57b import Incremental, batch_route, differentiable_scan, make_route, model_for, read_slot
from prepare import rows_for


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    torch.set_num_threads(1)
    torch.manual_seed(PLAN["rng"])
    rows=rows_for("A_val")
    row=next(r for r in rows if 60<len(r["ids"])<100 and max(r["query"][:50])>0)
    t=min(len(row["ids"])-1,70)
    xx=torch.tensor([row["ids"][:t]])
    pp=torch.tensor([[row["energy"]]])
    ss=torch.eye(7)[[SYSTEMS.index(row["system"])]]
    tests={}
    for arm in ("A1","A2","A3","A4","A0","W3"):
        model=model_for(arm,"cpu").eval()
        if arm in ("W3","A0"):
            with torch.inference_mode():
                z=model(xx,pp,ss)
            assert z.shape==(1,t,183) and torch.isfinite(z).all()
            tests[arm]=dict(shape=list(z.shape))
            continue
        model.routes=batch_route([row],t,"cpu")
        model.policy=arm
        with torch.no_grad():
            pure=model.base(xx,prop=pp,sym=ss)[0]
            zero=model(xx,pp,ss)
            assert torch.equal(pure,zero)
            model.adapter.alpha.fill_(1.)
            output=model(xx,pp,ss)
            stream=Incremental(model,arm)
            inc=torch.cat([stream(xx[:,:i+1],pp,ss)[0] for i in range(t)],1)
            err=float((inc-output).abs().max())
            assert err<=.00025,(arm,err)
            changed=xx.clone()
            limit=next(i for i in range(t//3, t-2) if row["query"][i]>=0)
            changed[0,limit+1:]=xx[0,limit+1:].flip(0)
            decl,readq,_=make_route(changed[0].tolist(),GrammarTrack())
            alt=rows[0].copy()
            alt.update(decl=decl,query=readq)
            model.routes=batch_route([alt],t,"cpu")
            difference=float((model(changed,pp,ss)[:,:limit+1]-output[:,:limit+1]).abs().max())
            assert difference<=.000025,(arm,difference)
            tests[arm]=dict(cache_logit_abs=err,suffix_delta=difference,zero_bitwise=True)
        if arm=="A3":
            y=torch.tensor([row["ids"][1:t+1]])
            flip=torch.zeros_like(y,dtype=torch.bool)
            model.routes=batch_route([row],t,"cpu")
            model.train()
            total,parts=loss(model,xx,y,pp,ss,flip)
            total.backward()
            nonzero=[n for n,v in model.adapter.named_parameters() if v.grad is not None and v.grad.norm()>0]
            assert "core.read.weight" in nonzero and "core.x.weight" in nonzero
            assert all(torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None)
            tests["backward"]=dict(active_adapter_grads=nonzero,k2_parts=[float(v.detach()) for v in parts])
        del model
    # Reference adjoint test verifies all projection derivatives of the independent SSD.
    shape=(1,32,4)
    x=torch.rand(*shape,32,dtype=torch.float64,requires_grad=True).float()
    logs=-torch.rand(*shape,requires_grad=True)
    dt=torch.rand(*shape,requires_grad=True)
    b=torch.rand(*shape,16,requires_grad=True)
    c=torch.rand(*shape,16,requires_grad=True)
    vals=(x,logs,dt,b,c)
    ss1,tail1=differentiable_scan(*vals)
    ss2,tail2=reference(*vals,torch.zeros(1,4,32,16))
    v1=torch.autograd.grad(ss1.mean()+tail1.mean(),vals,retain_graph=True)
    v2=torch.autograd.grad(ss2.mean()+tail2.mean(),vals)
    grad_error=max(float((a-b).abs().max()) for a,b in zip(v1,v2,strict=True))
    assert grad_error<=1e-5
    tests["SSD_gradient_abs"]=grad_error
    assert not torch.cuda.is_initialized()
    dump(DATA/"cpu_qa.json",dict(status="PASS",results=tests,cuda_initialized=False))
    print(tests,flush=True)


if __name__=="__main__":
    main()
