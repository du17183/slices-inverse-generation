"""MuToR register masking with MatterGPT absolute positions and an unchanged H1 decoder."""
from collections import Counter
from contextlib import contextmanager, nullcontext
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data45 import batch
from model27 import model, read_weight
from study50 import HERE, PLAN, START, data

REGISTER_PLAN=data(HERE/"config/mutor_plan.json")


@lru_cache(maxsize=12)
def register_mask(width, device):
    # Regular indices 0..T (condition then real positions); R_t occupies T+1+t.
    i=torch.arange(width+1,device=device)
    r=torch.arange(width,device=device)
    mask=torch.zeros((2*width+1,2*width+1),dtype=torch.bool,device=device)
    mask[:width+1,:width+1]=i[:,None]>=i[None,:]
    mask[width+1:,:width+1]=r[:,None]+1>=i[None,:]
    mask[width+1+r,width+1+r]=True
    return mask.contiguous()


def supervision(labels,d):
    if d<1:
        raise ValueError("Offset is counted from the current token")
    _, width=labels.shape
    pos=torch.arange(width,device=labels.device).expand_as(labels)+d-1
    target=labels.gather(1,pos.clamp_max(width-1))
    target=target.masked_fill(pos>=width,-100)
    last=labels.ne(-100).sum(-1,keepdim=True).sub(1).clamp_min(0)
    pos=torch.where(target.ne(-100),pos,last)
    return target,pos


def block_with_mask(block, x, visibility):
    attn=block.attn
    qkv=block.ln1(x)
    b,t,d=qkv.shape
    def split(proj):
        return proj(qkv).view(b,t,attn.n_head,d//attn.n_head).transpose(1,2)
    q,k,v=(split(layer) for layer in (attn.query,attn.key,attn.value))
    z=F.scaled_dot_product_attention(q,k,v,attn_mask=visibility,
         dropout_p=attn.attn_drop.p if attn.training else 0.,is_causal=False)
    x=x+attn.resid_drop(attn.proj(z.transpose(1,2).contiguous().view(b,t,d)))
    return x+block.mlp(block.ln2(x))


class MuToR(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.variant=REGISTER_PLAN[arm]
        self.base=model()
        self.base.load_state_dict(read_weight(START),strict=True)
        assert not self.base.uses_flash_attn, "P50 adapter expects MatterGPT's SDPA blocks"
        self.register_vector=nn.Parameter(torch.empty(1,self.base.head.in_features))
        nn.init.normal_(self.register_vector,std=REGISTER_PLAN["initializer_sd"])
        self.offset_rng=np.random.RandomState(PLAN["training_seed"])

    def draw(self):
        return int(self.offset_rng.randint(self.variant["offset_min"],self.variant["offset_max"]+1))

    def forward(self,x,y,prop,sym,d,vector_override=None):
        m=self.base
        b,t=x.shape
        assert t<=m.block_size and x.shape==y.shape
        aux_target,positions=supervision(y,d)
        inp=m.tok_emb(x)+m.pos_emb[:,:t]+m.type_emb.weight[1]
        reg=(self.register_vector if vector_override is None else vector_override)+m.pos_emb[0,positions]+m.type_emb.weight[1]
        body=m.drop(torch.cat((inp,reg),dim=1))
        pr=m.prop_nn(prop.unsqueeze(1) if prop.ndim==2 else prop)+m.type_emb.weight[0]
        sy=m.sym_nn(sym).unsqueeze(1)+m.type_emb.weight[2]
        mask=register_mask(t,x.device)
        a,c=torch.cat((pr,body),dim=1),torch.cat((sy,body),dim=1)
        for layer in m.blocks_1:
            a=block_with_mask(layer,a,mask)
        for layer in m.blocks_2:
            c=block_with_mask(layer,c,mask)
        scores=m.head(m.ln_f(m.linear(torch.cat((a,c),dim=-1))))
        return scores[:,1:t+1],scores[:,t+1:],aux_target

    @contextmanager
    def deployment(self):
        yield self.base

    def objective(self,x,y,prop,sym):
        self.last_lookahead=d=self.draw()
        h1,h2,targets=self(x,y,prop,sym,d)
        n=targets.ne(-100).sum()
        base=F.cross_entropy(h1.float().transpose(1,2),y,ignore_index=-100)
        aux=F.cross_entropy(h2.float().transpose(1,2),targets,ignore_index=-100,reduction="sum")/n.clamp_min(1)
        a=REGISTER_PLAN["auxiliary_weight"]
        b,t=x.shape
        dim=self.base.head.in_features
        # Extra per-registered-position projections + legal directed attention pairs.
        extra=3*(16*(2*b*t*12*dim**2+4*b*dim*(t*(t+1)//2+2*t))
                 +2*b*t*(2*dim**2+dim*self.base.head.out_features))
        return (1-a)*base+a*aux,base,aux,int(n),extra


@torch.inference_mode()
def validate(net,val,dev):
    net.eval()
    counts=Counter()
    filter_offsets=REGISTER_PLAN["validation_offsets"]
    for i in range(0,len(val),PLAN["batch"]):
        rows=val[i:i+PLAN["batch"]]
        x,y,_,p,s,_=(v.to(dev) for v in batch(rows))
        with torch.autocast("cuda",dtype=torch.bfloat16) if dev.type=="cuda" else nullcontext():
            main=net.base(x,prop=p,sym=s)[0]
        counts["hn"]+=int(y.ne(-100).sum())
        counts["hl"]+=float(F.cross_entropy(main.float().transpose(1,2),y,ignore_index=-100,reduction="sum"))
        rank=main.argmax(-1)
        for d in filter_offsets:
            with torch.autocast("cuda",dtype=torch.bfloat16) if dev.type=="cuda" else nullcontext():
                raw,future,labels=net(x,y,p,s,d)
            valid=labels.ne(-100)
            if dev.type=="cuda":
                counts["ordinary_argmax_mismatch"]+=int((raw.argmax(-1)!=rank).logical_and(y.ne(-100)).sum())
            counts[f"n{d}"]+=int(valid.sum())
            counts[f"loss{d}"]+=float(F.cross_entropy(future.float().transpose(1,2),labels,
                   ignore_index=-100,reduction="sum"))
            counts[f"correct{d}"]+=int(((future.argmax(-1)==labels)&valid).sum())
    metrics={"h1_nll":counts["hl"]/counts["hn"],"counts":dict(counts)}
    for d in filter_offsets:
        metrics[f"d{d}_nll"]=counts[f"loss{d}"]/counts[f"n{d}"]
        metrics[f"d{d}_top1"]=counts[f"correct{d}"]/counts[f"n{d}"]
    net.train()
    return metrics
