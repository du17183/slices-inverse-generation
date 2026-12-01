"""Group-exposure schedules and explicit property-only null conditioning."""
from collections import Counter
from contextlib import contextmanager
import hashlib
import math
import os

import numpy as np
import torch

from io29 import *
from model27 import model,read_weight,batch_pack,sequence_loss
from kv import KVDecoder

INITIAL=P27/"init/seed42_untrained.pt"
SYSTEM_CAP=PLAN["batch_size"]


def hash_seed(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str,parts)).encode()).digest()[:8],"big")


def choice(rec,arm,seed,epoch):
    raw=[rec["canonical"],*rec["alternate"]]
    g=rec["group"]
    if arm in {"A0","G0","G1","G3"}:
        return raw[0]
    if arm=="A1":
        return raw[hash_seed(seed,g,"fixed")%len(raw)]
    if arm=="A2":
        return raw[hash_seed(seed,g,"dynamic",epoch)%len(raw)]
    if arm=="A3":
        cycle,offset=divmod(epoch,len(raw))
        order=np.random.default_rng(hash_seed(seed,g,"balanced",cycle)).permutation(len(raw))
        return raw[int(order[offset])]
    raise ValueError(arm)


def packed_indices(rows_,seed,epoch):
    gen=np.random.default_rng(hash_seed(seed,"same-order",epoch))
    indexes=gen.permutation(len(rows_)).tolist()
    carry=[]
    nt=0
    for ix in indexes:
        t=len(rows_[ix]["canonical"]["slices"].split())+1
        if carry and (len(carry)==SYSTEM_CAP or nt+t>PLAN["batch_real_target_cap"]):
            yield carry
            carry=[]
            nt=0
        carry.append(ix)
        nt+=t
    if carry:
        yield carry


def model_input(rec,selected):
    return dict(Group_ID=rec["group"],SLICES=selected["slices"],Energy=rec["Energy"],Crystal_System=rec["Crystal_System"])


def blank_vector(net):
    width=net.prop_nn.out_features
    rng=torch.Generator(device="cpu").manual_seed(hash_seed(SEED,"explicit-null")%(2**62))
    return torch.nn.Parameter(torch.randn(width,generator=rng).mul(.02).to(net.prop_nn.bias.device))


@contextmanager
def null_entries(net,p_mask,null):
    """Move only the property projection for masked samples onto a learned missing vector."""
    if p_mask is None:
        yield
        return
    def modify(m,inp,output):
        if output.shape[0]!=p_mask.numel():
            raise ValueError("Null mask does not match effective physical batch")
        mask=p_mask.reshape((p_mask.numel(),)+(1,)*(output.ndim-1)).to(output.device)
        return torch.where(mask,null.to(output.dtype).expand_as(output),output)
    hook=net.prop_nn.register_forward_hook(modify)
    try:
        yield
    finally:
        hook.remove()


def mix(conditional,unconditional,gamma):
    if gamma==0:
        return unconditional
    if gamma==1:
        return conditional
    return unconditional+gamma*(conditional-unconditional)


class CachedModel:
    def __init__(self,net,null,gamma=1.0,uncached=False):
        self.net=net
        self.predict=net if uncached else KVDecoder(net)
        self.null=null
        self.gamma=float(gamma)
        self.physical_calls=0
        self.logical_row_calls=0

    def get_block_size(self):
        return self.net.get_block_size()

    def __call__(self,x,prop,sym):
        n=len(x)
        self.physical_calls+=1
        if self.gamma==1:
            self.logical_row_calls+=n
            return self.predict(x,prop=prop,sym=sym)
        if self.gamma==0:
            self.logical_row_calls+=n
            missing=torch.ones(n,dtype=torch.bool,device=x.device)
            with null_entries(self.net,missing,self.null):
                return self.predict(x,prop=prop,sym=sym)
        self.logical_row_calls+=2*n
        missing=torch.arange(2*n,device=x.device)>=n
        with null_entries(self.net,missing,self.null):
            scores=self.predict(x.repeat(2,1),prop=prop.repeat(2,1),sym=sym.repeat(2,1))[0]
        out=mix(scores[:n],scores[n:],self.gamma)
        return out,None,None,None


def cpu_contract():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    assert read(DATA/"eos_gate.json")["passed"]
    torch.set_num_threads(2)
    lock=read(DATA/"view_lock.json")
    assert lock["train_groups_with_alternative"]>=PLAN["augmentation_min_noncanonical_groups"]
    recs=read(DATA/"train_views.json")
    expected={}
    n_ep=PLAN["train_epochs"]
    for arm in ("A0","A1","A2","A3"):
        counts=Counter()
        lengths=Counter()
        identities={}
        loads=[]
        for ep in range(n_ep):
            epoch_counts=Counter()
            for ix in packed_indices(recs,SEED,ep):
                tokens=0
                for i in ix:
                    r=recs[i]
                    v=choice(r,arm,SEED,ep)
                    assert v in [r["canonical"],*r["alternate"]]
                    count=len(v["slices"].split())+1
                    assert count==len(r["canonical"]["slices"].split())+1
                    tokens+=count
                    epoch_counts[r["group"]]+=1
                    counts[r["group"],v["id"]]+=1
                    identities.setdefault(r["group"],set()).add(v["id"])
                assert tokens<=PLAN["batch_real_target_cap"] and len(ix)<=SYSTEM_CAP
                lengths[ep]+=tokens
                loads.append((len(ix),tokens))
            assert len(epoch_counts)==len(recs) and all(v==1 for v in epoch_counts.values())
        if arm=="A1":
            assert all(len(ids)==1 for ids in identities.values())
        if arm=="A3":
            assert all(max(x)-min(x)<=1 for x in [[counts[r["group"],v["id"]]
                for v in [r["canonical"],*r["alternate"]]] for r in recs])
        if arm=="A2":
            assert sum(len(s)>1 for s in identities.values())>1200
        expected[arm]=dict(batches=len(loads),tokens=sum(lengths.values()),
                           actual_group_exposures=sum(counts.values()),
                           group_multi_view_exposure=sum(len(x)>1 for x in identities.values()),
                           batch_profile_sha256=hashlib.sha256(repr(loads).encode()).hexdigest())
    assert len({m["batch_profile_sha256"] for m in expected.values()})==1
    d=read(P27/"data_manifest/initialization_lock.json")
    assert digest(INITIAL)==d["weight_sha256"]
    m=model().eval()
    old=[]
    for old_label,path in [
        ("P14",EXP/"baseline_eform_seed42/baseline.pt"),
        ("P17_M1",EXP/"P17_cross_attention/runs/eform/42/M1/model.pt"),
        ("P27_stage1",P27/"runs/42/pretrain/model.pt"),
        *[(i,P27/"runs/42"/i/"model.pt") for i in ("T0","T1","T2","T3","T0equal")],
        ("P27_clean",INITIAL),
    ]:
        m.load_state_dict(read_weight(path),strict=True)
        old.append(dict(label=old_label,path=str(path.relative_to(ROOT)),sha=digest(path),strict_load=True))
    x=torch.tensor([[BOS,0,1,2],[BOS,4,5,6]],dtype=torch.long)
    p=torch.tensor([[-.5],[.2]],requires_grad=True)
    s=torch.eye(7)[[2,3]]
    theta=blank_vector(m)
    missing=torch.tensor([True,True])
    with torch.no_grad():
        r=m(x,prop=p,sym=s)[0]
        off=CachedModel(m,theta,1,uncached=True)(x,p,s)[0]
        assert torch.equal(r,off)
        with null_entries(m,missing,theta):
            null=m(x,prop=p,sym=s)[0]
            assert torch.equal(null,m(x,prop=p+81,sym=s)[0])
            xx=x.clone()
            xx[0,-1]=20
            assert torch.allclose(null[:,:-1],m(xx,prop=p,sym=s)[0][:,:-1],atol=1e-6,rtol=0)
        assert torch.equal(null,CachedModel(m,theta,0,uncached=True)(x,p,s)[0])
        z=CachedModel(m,theta,1.5,uncached=True)(x,p,s)[0]
        assert torch.allclose(z,mix(r,null,1.5),atol=1e-5,rtol=0)
        assert not torch.equal(null,r)
        assert not torch.allclose(theta,m.prop_nn(torch.zeros(1,1))[0])
        dimerr=[]
        for gamma in (0,.5,1,1.5,2):
            calc=CachedModel(m,theta,gamma)
            zz=torch.cat([calc(x[:,:i+1],p,s)[0] for i in range(x.shape[1])],1)
            bb=CachedModel(m,theta,gamma,uncached=True)(x,p,s)[0]
            error=float((bb-zz).abs().max())
            assert error<1e-4
            dimerr.append(error)
    with null_entries(m,torch.tensor([True,False]),theta):
        z=m(x,prop=p,sym=s)[0]
        z[0].sum().backward()
    assert theta.grad.norm()>0 and float(p.grad.abs().max())==0.0
    dump(DATA/"cpu_contract.json",dict(ready=True,token_schedule=expected,arch_parameters=sum(x.numel() for x in m.parameters()),
         extra_null_parameters=int(theta.numel()),paired_gamma0_bitwise=True,paired_gamma1_bitwise=True,
         maximum_kv_logit_difference=max(dimerr),masked_property_gradient_max=0.,no_future=True,
         historical_weights=old,p0_evaluation_pass=read(P28/"data/proxy_audit.json")["pass_gate"]))
    print("CPU data, sequence budgets and Null/CFG contracts passed",expected,flush=True)


if __name__=="__main__":
    cpu_contract()
