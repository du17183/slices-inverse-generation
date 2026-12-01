"""Pointer heads with exactly count-matched hidden-only controls."""
import math

import torch
from torch import nn
from torch.nn import functional as F

FACTORS={
    "B0":(False,False,False,False,False),
    "Element":(True,False,False,False,False),
    "Declaration":(False,True,False,False,False),
    "NIAM":(True,True,False,False,False),
    "NIAM_Control":(True,True,False,False,True),
    "Role":(False,False,True,False,False),
    "Edge":(False,False,False,True,False),
    "RCRQ":(False,False,True,True,False),
    "RCRQ_Control":(False,False,True,True,True),
    "ICRA":(True,True,True,True,False),
    "ICRA_Control":(True,True,True,True,True),
}
BASE_VARIANTS=tuple(k for k in FACTORS if not k.startswith("ICRA"))
CONTROLS={"NIAM":"NIAM_Control","RCRQ":"RCRQ_Control","ICRA":"ICRA_Control"}


class ReferenceHead(nn.Module):
    def __init__(self, variant, key, query):
        super().__init__()
        self.variant=variant
        ee,dd,rr,aa,self.hidden_only=FACTORS[variant]
        self.k=nn.Parameter(key.detach().clone())
        self.q=nn.Parameter(query.detach().clone())
        self.e=nn.Parameter(torch.zeros((183,96))) if ee else None
        self.d=nn.Parameter(torch.zeros((415,96))) if dd else None
        self.r=nn.Parameter(torch.zeros((2,96))) if rr else None
        self.anchor=nn.Parameter(torch.zeros((96,512))) if aa else None

    def residual_memory(self, weight, hidden, ids):
        if self.hidden_only:
            channels=hidden[...,:weight.shape[0]]
            return F.normalize(channels,dim=-1,eps=1e-6)@weight
        return F.embedding(ids.clamp_min(0),weight)

    def forward(self,x,dec,e,pos,role,anchor,legal):
        # Mask hidden slots immediately, then mask logits again. Future slots cannot affect any output.
        dec=dec.masked_fill(~legal[:,:,None],0)
        key=F.linear(dec,self.k)
        q=F.linear(x,self.q)
        key_res=0.
        if self.e is not None:
            key_res=key_res+self.residual_memory(self.e,dec,e)
        if self.d is not None:
            key_res=key_res+self.residual_memory(self.d,dec,pos)
        if isinstance(key_res,torch.Tensor):
            key=key+.25*(F.layer_norm(key+key_res,(96,))-F.layer_norm(key,(96,)))
        if self.r is not None:
            r=F.normalize(x[:,:2],dim=-1,eps=1e-6)@self.r if self.hidden_only else F.embedding(role-2,self.r)
            q=q+.25*r
        if self.anchor is not None:
            if self.hidden_only:
                local=x
            else:
                local=dec[torch.arange(len(dec),device=x.device),anchor.clamp_min(0)]
                local=local.masked_fill((anchor<0)[:,None],0)
            q=q+.25*F.linear(local,self.anchor)
        return ((key*q[:,None]).sum(-1)/math.sqrt(96)).masked_fill(~legal,-torch.inf)


def cpu_invariance():
    gen=torch.Generator().manual_seed(42)
    key,query=[torch.randn(96,512,generator=gen)*.025 for _ in range(2)]
    x=torch.randn(2,512,generator=gen)
    d=torch.randn(2,20,512,generator=gen)
    e=torch.ones(2,20,dtype=torch.long)
    pos=torch.arange(20).expand(2,20)
    role=torch.tensor([2,3])
    anchor=torch.tensor([-1,2])
    mask=torch.arange(20)[None]<torch.tensor([[7],[5]])
    alt=d.clone()
    alt[~mask]=1e4
    fixture=ReferenceHead("B0",key,query)(x,d,e,pos,role,anchor,mask)
    for typ in FACTORS:
        m=ReferenceHead(typ,key,query)
        torch.testing.assert_close(fixture,m(x,d,e,pos,role,anchor,mask),atol=1e-6,rtol=1e-6)
        with torch.no_grad():
            for p in m.parameters():
                p.add_(torch.randn(p.shape,generator=gen)*.001)
        true=m(x,d,e,pos,role,anchor,mask)
        torch.testing.assert_close(true,m(x,alt,e,pos,role,anchor,mask),rtol=0,atol=0)
        loss=F.cross_entropy(true,torch.tensor([0,1]))
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    for variant,control in CONTROLS.items():
        def count(n):return sum(p.numel() for p in ReferenceHead(n,key,query).parameters())
        assert count(variant)==count(control)
    return dict(variant_count=len(FACTORS),finite_gradients=True,active_prefix_identical=True,
                parameter_matching={v:sum(p.numel() for p in ReferenceHead(v,key,query).parameters()) for v in CONTROLS})
