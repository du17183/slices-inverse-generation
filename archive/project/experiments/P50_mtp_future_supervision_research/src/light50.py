"""Isolated LightMTP Eq. (1)–(9) port and time-index ablation."""
from collections import Counter
from contextlib import contextmanager, nullcontext

import torch
from torch import nn
from torch.nn import functional as F

from data45 import batch
from model27 import model, read_weight
from study50 import HERE, PLAN, START, data

CONFIG=data(HERE/"config/light_plan.json")


def terms(pred, mid, valid, offsets, same=False):
    """Return numerator and denominator vectors; one term per independent output slice."""
    target=F.normalize(mid.detach().float(),dim=-1)
    loss=F.normalize(pred.float(),dim=-1)
    sums=[]
    ns=[]
    for j,d in enumerate(offsets):
        length=mid.shape[1]-d
        if length<=0:
            sums.append(pred[:,:,j].sum()*0.)
            ns.append(valid.new_zeros((),dtype=torch.long))
            continue
        ok=valid[:,:length]&valid[:,d:]
        reference=target[:,:length] if same else target[:,d:]
        angular=1-(loss[:,:length,j]*reference).sum(-1)
        sums.append((angular*ok).sum())
        ns.append(ok.sum())
    return torch.stack(sums),torch.stack(ns)


def varreg(mid, valid):
    normalized=F.normalize(mid.float(),dim=-1)
    return ((normalized*valid.unsqueeze(-1)).sum(1)/valid.sum(1,keepdim=True).clamp_min(1)).norm(dim=-1).mean()


class LightMTP(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.same=arm=="L5"
        self.base=model()
        self.base.load_state_dict(read_weight(START),strict=True)
        dim=self.base.head.in_features
        self.horizon=CONFIG["horizon"]
        self.extra=nn.Sequential(nn.Linear(dim,dim,bias=False),nn.GELU(),
                                 nn.Linear(dim,dim*self.horizon,bias=False))
        for layer in (self.extra[0],self.extra[2]):
            nn.init.normal_(layer.weight,std=CONFIG["input_initializer_sd"])

    def forward(self,x,p,s):
        b=self.base
        depth=CONFIG["target_branch_layer_one_based"]-1
        middles=[]
        final=[]
        def read_middle(_,args,out):
            middles.append(out[0])
        def read_final(_,args):
            final.append(args[0])
        with b.blocks_1[depth].register_forward_hook(read_middle), b.blocks_2[depth].register_forward_hook(read_middle), b.head.register_forward_pre_hook(read_final):
            logits=b(x,prop=p,sym=s)[0]
        assert len(middles)==2 and len(final)==1
        middle=.5*(middles[0][:,1:]+middles[1][:,1:])
        pred=self.extra(final[0][:,1:]).unflatten(-1,(self.horizon,middle.shape[-1]))
        return logits,pred,middle

    def objective(self,x,y,p,s):
        raw,pred,mid=self(x,p,s)
        valid=y.ne(-100)
        l1=F.cross_entropy(raw.float().transpose(1,2),y,ignore_index=-100)
        sums,counts=terms(pred,mid,valid,range(1,self.horizon+1),self.same)
        aux=(sums/counts.clamp_min(1)).sum()
        h=self.base.head.in_features
        flop=6*y.numel()*h*h*(1+self.horizon)
        return l1+CONFIG["auxiliary_weight"]*aux,l1,aux,int(counts.sum()),flop

    @contextmanager
    def deployment(self):
        yield self.base


@torch.inference_mode()
def validate(net,val,dev):
    net.eval()
    c=Counter()
    dim=net.base.head.in_features
    moment=torch.zeros((dim,dim),device=dev)
    mean=torch.zeros(dim,device=dev)
    for i in range(0,len(val),PLAN["batch"]):
        x,y,_,p,s,_=(v.to(dev) for v in batch(val[i:i+PLAN["batch"]]))
        with torch.autocast("cuda",dtype=torch.bfloat16) if dev.type=="cuda" else nullcontext():
            raw,pred,mid=net(x,p,s)
        valid=y.ne(-100)
        sums,counts=terms(pred,mid,valid,range(1,net.horizon+1),net.same)
        for d,(v,n) in enumerate(zip(sums.tolist(),counts.tolist(),strict=True),1):
            c[f"d{d}_loss"]+=v
            c[f"d{d}_count"]+=n
        c["h1"]+=float(F.cross_entropy(raw.float().transpose(1,2),y,ignore_index=-100,reduction="sum"))
        c["n"]+=int(valid.sum())
        unit=F.normalize(mid[valid].float(),dim=-1)
        moment+=unit.T@unit
        mean+=unit.sum(0)
        c["variance_norm_bsum"]+=float(varreg(mid,valid))*y.shape[0]
        c["batch_rows"]+=y.shape[0]
    mean/=c["n"]
    covariance=moment/c["n"]-torch.outer(mean,mean)
    rank=float(covariance.trace().square()/covariance.square().sum().clamp_min(1e-15))
    per={f"d{i}_cosine_loss":c[f"d{i}_loss"]/c[f"d{i}_count"] for i in range(1,net.horizon+1)}
    net.train()
    return dict(counts=dict(c),h1_nll=c["h1"]/c["n"],aux_loss=sum(per.values()),
                target_effective_rank=rank,mean_direction_norm=c["variance_norm_bsum"]/c["batch_rows"],**per)
