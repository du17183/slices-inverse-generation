"""CPU-only frozen-backbone point-condition adapter experiment."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import math
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from common import DESIGN,HERE,ROOT,load,records,write
from models import STOI,build,setup,state_digest,tensors

CFG=DESIGN["adapter"]
ARMS=("A0L","A1_MLP","A2_RBF")
DATA=None
SPEC=None
COND=None


def gaussian_basis(train,n):
    v=np.asarray(train,dtype=np.float64)
    q=np.quantile(v,np.linspace(.05,.95,n))
    sig=np.r_[q[1]-q[0],(q[2:]-q[:-2])/2,q[-1]-q[-2]]
    sd=float(np.std(v))
    widths=np.maximum(sig,CFG["basis_min_width_sd_fraction"]*sd)
    phi=np.exp(-.5*((v[:,None]-q)/widths)**2)
    se=np.linalg.svd(phi,compute_uv=False)
    assert (widths>0).all() and len(np.unique(q))==n and np.isfinite(phi).all()
    return dict(k=n,centers=q.tolist(),widths=widths.tolist(),mean=float(v.mean()),sd=sd,
                singular_values=se.tolist(),condition_number=float(se[0]/se[-1]),
                min_max_basis_on_train=float(phi.max(1).min()))


class Adapter(nn.Module):
    def __init__(self,arm,spec,dim):
        super().__init__()
        self.arm=arm
        self.register_buffer("center",torch.tensor(spec["mean"],dtype=torch.float32))
        self.register_buffer("scale",torch.tensor(spec["sd"],dtype=torch.float32))
        if arm=="A1_MLP":
            self.pre=nn.Linear(1,spec["k"])
        if arm=="A2_RBF":
            self.register_buffer("centers",torch.tensor(spec["centers"],dtype=torch.float32))
            self.register_buffer("widths",torch.tensor(spec["widths"],dtype=torch.float32))
        self.projection=nn.Linear(2 if arm=="A0L" else spec["k"],dim,bias=False)
        nn.init.zeros_(self.projection.weight)

    def forward(self,c):
        u=(c-self.center)/self.scale
        if self.arm=="A0L":
            features=torch.cat((u,torch.ones_like(u)),dim=-1)
        elif self.arm=="A1_MLP":
            features=F.silu(self.pre(u))
        elif self.arm=="A2_RBF":
            features=torch.exp(-.5*((c-self.centers)/self.widths).square())
        else:
            raise ValueError(self.arm)
        return self.projection(features)*(c>0).to(c.dtype)


def attach(model,adapter):
    return model.prop_nn.register_forward_hook(lambda _module,args,output:output+adapter(args[0]))


def install_inputs():
    global DATA,SPEC,COND
    DATA=records()
    positive=[r["bandgap"] for r in DATA.values() if r["split"]=="train" and r["bandgap"]>0]
    assert len(positive)==680
    SPEC=gaussian_basis(positive,CFG["basis"])
    prev=ROOT/"experiments/P21_condition_curriculum/data"
    COND={s:load(prev/f"frozen_bandgap_{s}.json") for s in DESIGN["seeds"]}
    for seed in DESIGN["seeds"]:
        assert set(r["group"] for r in COND[seed]["groups"])=={g for g,r in DATA.items() if r["split"]=="val"}
        assert len({r["group"] for r in COND[seed]["groups"] if r["label"]>0 and
                    r["conditions"][0]["supported"] and any(c["name"].startswith("near") for c in r["conditions"])})==103
    return dict(train_nonzero=len(positive),basis_diagnostics_4=gaussian_basis(positive,4),frozen_basis_8=SPEC)


def loss_of(z,y,keep):
    ee=F.cross_entropy(z.transpose(1,2),y,reduction="none")
    return ee[keep].mean()


def gate():
    setup(DESIGN["workers"]["threads"])
    basis=install_inputs()
    model,identity=build("bandgap",42,"M1")
    batch=sorted((x for x in DATA.values() if x["split"]=="train" and 60<len(x["words"])<100 and x["bandgap"]>0),
                 key=lambda x:x["group"])[:4]
    x,y,sym,keep,_=tensors(batch)
    prop=torch.tensor([[r["bandgap"]] for r in batch],dtype=torch.float32)
    zero=torch.zeros_like(prop)
    with torch.no_grad():
        original=model(x,prop=prop,sym=sym)[0]
        original_zero=model(x,prop=zero,sym=sym)[0]
        shifted=model(x,prop=prop+.175,sym=sym)[0]
    assert torch.isfinite(original).all()
    conditional_response=float((original-shifted).abs().max())
    assert conditional_response>1.e-6
    rec={}
    for arm in ARMS:
        torch.random.default_generator.manual_seed(CFG["seed_base"]+42)
        head=Adapter(arm,SPEC,identity["conditioning_dim"])
        removed=attach(model,head)
        logits=model(x,prop=prop,sym=sym)[0]
        assert torch.equal(logits,original)
        loss=loss_of(logits,y,keep)
        loss.backward()
        norms=[float(p.grad.norm()) for p in head.parameters()]
        assert all(np.isfinite(norms)) and float(head.projection.weight.grad.norm())>0
        assert all(p.grad is None for p in model.parameters())
        with torch.no_grad():
            head.projection.weight.add_(.01)
            assert torch.equal(model(x,prop=zero,sym=sym)[0],original_zero)
        removed.remove()
        rec[arm]=dict(n_parameters=sum(p.numel() for p in head.parameters()),zero_init_bitwise=True,
                      c0_zero_after_nonzero_weight=True,grad_norms=norms)
    assert not torch.cuda.is_initialized()
    write("data/adapter_cpu_gate.json",dict(checkpoint=identity,arms=rec,basis=basis,
        max_delta_logits_when_probe_condition_changes=conditional_response,
        nonzero_validation_with_near_alternatives=103,status="PASS",seed42_archived_reference=True))
    print("PASS: frozen differentiable condition module and zero-path equality",flush=True)


def order(seed):
    supported=sorted((r for r in DATA.values() if r["split"]=="train" and r["bandgap"]>0),
                     key=lambda r:(len(r["words"]),r["group"]))
    rng=np.random.default_rng(CFG["seed_base"]+seed)
    batches=[]
    while len(batches)<CFG["steps"]:
        opts=[]
        for offset in range(0,len(supported),64):
            block=supported[offset:offset+64]
            choose=rng.permutation(len(block))
            opts.extend([[block[i] for i in choose[j:j+CFG["batch"]]]
                         for j in range(0,len(choose),CFG["batch"])])
        batches.extend([opts[i] for i in rng.permutation(len(opts))])
    assert all(len(x)==CFG["batch"] for x in batches[:CFG["steps"]])
    return batches[:CFG["steps"]]


@torch.inference_mode()
def evaluate(model,seed):
    result=[]
    source=sorted(COND[seed]["groups"],key=lambda r:r["length"])
    for off in range(0,len(source),3):
        tests=source[off:off+3]
        batch=[DATA[r["group"]] for r in tests for _ in r["conditions"]]
        attr=torch.tensor([[c["value"]] for r in tests for c in r["conditions"]],dtype=torch.float32)
        x,y,sym,_,_=tensors(batch)
        logits=model(x,prop=attr,sym=sym)[0]
        assert torch.isfinite(logits).all()
        lp=F.log_softmax(logits,dim=-1)
        loss=-lp.gather(-1,y.unsqueeze(-1)).squeeze(-1)
        start=0
        for r in tests:
            m=len(r["conditions"])
            n=r["length"]+1
            pos=slice(start,start+m)
            z=logits[pos,:n]
            local=lp[pos,:n]
            p=local.exp()
            midpoint=torch.logaddexp(local,local[0])-math.log(2)
            d=z-z[0]
            d=d-d.mean(-1,keepdim=True)
            out=[]
            for i,c in enumerate(r["conditions"]):
                out.append(dict(name=c["name"],value=c["value"],supported=c["supported"],
                    nll=float(loss[start+i,:n].mean()),
                    eos_nll=float(loss[start+i,n-1]),
                    tv=float(.5*(p[i]-p[0]).abs().sum(-1).mean()),
                    js=max(0.,float(.5*((p[i]*(local[i]-midpoint[i])).sum(-1)
                                     +(p[0]*(local[0]-midpoint[i])).sum(-1)).mean())),
                    centered_logit_rms=float(d[i].square().mean().sqrt()),
                    top1_shift=float((z[i].argmax(-1)!=z[0].argmax(-1)).float().mean())))
            start+=m
            result.append(dict(group=r["group"],gap=r["label"],conditions=out))
        assert start==len(batch)
    return result


def worker(item):
    arm,seed=item
    start=time.monotonic()
    setup(DESIGN["workers"]["threads"])
    model,identity=build("bandgap",seed,"M0" if arm=="M0" else "M1")
    original=state_digest(model)
    journal=[]
    scores=None
    if arm!="M0":
        assert identity["sha256"]==COND[seed]["identity"]["sha256"]
        torch.random.default_generator.manual_seed(CFG["seed_base"]+seed)
        head=Adapter(arm,SPEC,identity["conditioning_dim"])
        hook=attach(model,head)
        opt=torch.optim.AdamW(head.parameters(),lr=CFG["lr"],weight_decay=CFG["weight_decay"])
        for i,batch in enumerate(order(seed),start=1):
            xs,yd,systems,keep,_=tensors(batch)
            attr=torch.tensor([[r["bandgap"]] for r in batch],dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            z=model(xs,prop=attr,sym=systems)[0]
            loss=loss_of(z,yd,keep)
            assert torch.isfinite(loss)
            loss.backward()
            gn=torch.nn.utils.clip_grad_norm_(head.parameters(),CFG["clip"],error_if_nonfinite=True)
            opt.step()
            journal.append(dict(step=i,loss=float(loss.detach()),gradient_norm=float(gn),tokens=int(keep.sum()),
                                groups=[r["group"] for r in batch]))
        with (HERE/f"data/{arm}_seed{seed}_adapter.npz").open("xb") as out:
            np.savez(out,**{k:v.detach().numpy() for k,v in head.state_dict().items()})
        scores=evaluate(model,seed)
        hook.remove()
        # Comparing exact inference through a nonzero adapter at zero condition.
        demo=[r for r in DATA.values() if r["split"]=="val" and r["bandgap"]==0][:4]
        x,_,sym,_,_=tensors(demo)
        with torch.no_grad():
            p=torch.zeros((len(demo),1))
            before=model(x,prop=p,sym=sym)[0]
            repeat=attach(model,head)
            after=model(x,prop=p,sym=sym)[0]
            repeat.remove()
            assert torch.equal(before,after)
    else:
        scores=evaluate(model,seed)
    preserved=state_digest(model)
    assert original==preserved and all(w.grad is None for w in model.parameters())
    assert not torch.cuda.is_initialized()
    write(f"data/{arm}_seed{seed}.json",dict(arm=arm,seed=seed,identity=identity,steps=journal,
          frozen_state_digest_before=original,frozen_state_digest_after=preserved,
          predictions=scores,cpu_s=time.monotonic()-start))
    return arm,seed,len(journal),time.monotonic()-start


def fit():
    assert load(HERE/"data/adapter_cpu_gate.json")["status"]=="PASS"
    install_inputs()
    with ProcessPoolExecutor(max_workers=DESIGN["workers"]["arms"]) as pool:
        futures=[pool.submit(worker,(arm,seed)) for seed in DESIGN["seeds"] for arm in (*ARMS,"M0")]
        for item in as_completed(futures):
            print(item.result(),flush=True)
    print("PASS: nine independent adapter arms and three historical M0 references",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("gate","fit"))
    if parser.parse_args().stage=="gate":
        gate()
    else:
        fit()
