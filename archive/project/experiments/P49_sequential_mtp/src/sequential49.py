"""K=2 teacher-conditioned future prediction on the unmodified MatterGPT path."""
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F

from data45 import EOS, START
from model27 import model, read_weight
from model import Block
from mtp45 import ce


def alignment(targets):
    """At tensor index i, H1 target is s[i+1] and H2 target is s[i+2]."""
    stop=(targets.eq(EOS) | targets.lt(0)).cumsum(dim=1)
    future=torch.full_like(targets,-100)
    future[:,:-1]=targets[:,1:]
    valid=stop.eq(0)&future.ge(0)
    teacher=targets.masked_fill(~valid,0)
    return teacher,future.masked_fill(~valid,-100)


class SequentialMTP(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in ("M3","M4"):
            raise ValueError(mode)
        self.mode=mode
        self.k=2
        self.base=model()
        if self.base.uses_flash_attn:
            raise ValueError("The original MatterGPT SDPA implementation is required")
        self.base.load_state_dict(read_weight(START),strict=True)
        d=self.base.config.n_embd
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(450423)
            self.future=Block(self.base.config)
            self.future.apply(self.base._init_weights)
            for out in (self.future.attn.proj,self.future.mlp[2]):
                nn.init.zeros_(out.weight)
                nn.init.zeros_(out.bias)
            self.hidden_norm=nn.RMSNorm(d,eps=1e-6)
            self.input_norm=nn.RMSNorm(d,eps=1e-6)
            self.fusion=nn.Linear(2*d,d,bias=False)
            self.fusion.apply(self.base._init_weights)
            self.output_norm=nn.RMSNorm(d,eps=1e-6)
            if mode=="M4":
                self.constant=nn.Parameter(torch.empty(d))
                nn.init.normal_(self.constant,std=.02)

    @contextmanager
    def deployment(self):
        yield self.base

    def forward(self,x,props,sym,teacher=None,*,return_hidden=False):
        if teacher is None and not return_hidden:
            return self.base(x,prop=props,sym=sym)[0]
        capture=[]
        handle=self.base.head.register_forward_pre_hook(lambda module,args:capture.append(args[0][:,1:]))
        try:
            raw=self.base(x,prop=props,sym=sym)[0]
        finally:
            handle.remove()
        if len(capture)!=1:
            raise RuntimeError("Expected one backbone output before H1")
        hidden,=capture
        if teacher is None:
            return raw,None,hidden
        assert teacher.shape==x.shape and teacher.dtype==torch.long
        em=self.base.tok_emb(teacher) if self.mode=="M3" else self.constant.expand_as(hidden)
        merged=self.fusion(torch.cat((self.hidden_norm(hidden),self.input_norm(em)),dim=-1))
        after,_=self.future(merged)
        return raw,self.base.head(self.output_norm(after)),hidden


def objective(model,x,y,props,sym):
    teacher,target=alignment(y)
    main,future,_=model(x,props,sym,teacher)
    l1=ce(main,y)
    l2=F.cross_entropy(future.float().transpose(1,2),target,ignore_index=-100,reduction="sum")/target.ne(-100).sum().clamp_min(1)
    return .5*(l1+l2), l1, l2
