"""Independent causal future heads with the shared official unembedding."""
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F

from model27 import model, read_weight
from model import Block
from data45 import START, aux_targets, PLAN


class WideResidual(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.norm=nn.LayerNorm(d)
        self.up=nn.Linear(d,3074)
        self.down=nn.Linear(3074,d)
        nn.init.zeros_(self.down.weight)
        nn.init.zeros_(self.down.bias)

    def forward(self,x):
        return x+self.down(F.gelu(self.up(self.norm(x))))


class Architecture(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.base=model()
        if self.base.uses_flash_attn:
            raise ValueError("Historical KV contract requires the original SDPA path")
        self.base.load_state_dict(read_weight(START),strict=True)
        self.arm=arm
        self.k=3 if arm in ("M3","M4","M3F") else (2 if arm=="M3K2" else 1)
        self.extra=nn.ModuleList()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(450423)
            if arm=="M2":
                self.extra.extend(WideResidual(512) for _ in range(2))
            else:
                for _ in range(self.k-1):
                    b=Block(self.base.config)
                    b.apply(self.base._init_weights)
                    for out in (b.attn.proj,b.mlp[2]):
                        nn.init.zeros_(out.weight)
                        nn.init.zeros_(out.bias)
                    self.extra.append(b)

    def transformed(self,h):
        for module in self.extra:
            h=module(h)
        return h

    @contextmanager
    def deployment(self):
        handle=self.base.head.register_forward_pre_hook(lambda unused,args:(self.transformed(args[0]),)) if self.arm=="M2" else None
        try:
            yield self.base
        finally:
            if handle is not None:
                handle.remove()

    def forward(self,x,p,s,aux=False,return_hidden=False):
        capture=[]
        def save(module,args):
            capture.append(args[0][:,1:])
        handle=self.base.head.register_forward_pre_hook(save) if aux or return_hidden else None
        try:
            with self.deployment() as base:
                nxt=base(x,prop=p,sym=s)[0]
        finally:
            if handle is not None:
                handle.remove()
        if not aux and not return_hidden:
            return nxt
        if len(capture)!=1:
            raise RuntimeError("Expected exactly one official head entrance")
        hidden=capture[0]
        future=()
        if aux and self.k>1:
            future=tuple(self.base.head(b(hidden)[0]) for b in self.extra)
        return nxt,future,hidden


def ce(z,y):
    return F.cross_entropy(z.float().reshape(-1,z.shape[-1]),y.reshape(-1),ignore_index=-100)


def loss(m,x,y,p,s,swap):
    if m.k==1:
        main=ce(m(x,p,s),y)
        return main,(main,)
    nxt,future,_=m(x,p,s,aux=True)
    targets=aux_targets(y,swap,ea=m.arm=="M4")
    components=(ce(nxt,y),*(ce(out,yt) for out,yt in zip(future,targets[:len(future)],strict=True)))
    return sum(components)/len(components),components
