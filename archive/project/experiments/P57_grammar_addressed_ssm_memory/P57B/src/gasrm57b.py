"""Exact P56 adapter with differentiable SSD and strictly causal content controls."""
from contextlib import contextmanager
import math

import torch
from torch import nn
from torch.nn import functional as F

from arch46 import Replica
from io27 import BOS, EOS, WINDOW
from kv import KVDecoder
from memory import Adapter, Event
from model_cache import GrammarTrack
from recurrence import load_ssd_oracle, projection

from common import HIST, INIT, P57

_ORACLE = None


def differentiable_scan(x, logs, dt, b, c):
    global _ORACLE
    if _ORACLE is None:
        _ORACLE=load_ssd_oracle()
    with torch.autocast(x.device.type,enabled=False):
        pad=(-x.shape[1])%16
        args=(x.float()*dt[...,None],logs.float(),b.float(),c.float())
        padded=[F.pad(v,(0,0)*(v.ndim-2)+(0,pad)) if pad else v for v in args]
        y,state=_ORACLE(*padded,block_len=16)
        return y[:,:x.shape[1]],state


def make_route(ids,tracker):
    if len(ids)>WINDOW+1:
        raise ValueError("Frozen supervised target exceeds window")
    state,ev=tracker.parse(ids[:WINDOW],strict=False)
    if len(ids)>WINDOW:
        # EOS is a supervised label at 415, never a model input at 415.
        if ids[-1]!=EOS:
            raise ValueError("Unexpected terminal label at the context boundary")
        ev.append(Event("EOS",WINDOW,state.n))
    pos=[-1]*tracker.slots
    reads=[]
    for e in ev:
        if e.write>=0:
            assert pos[e.write]==-1
            pos[e.write]=e.position
        reads.append(e.query)
    return pos,reads,ev


def batch_route(rows,t,device):
    declare=torch.as_tensor([r["decl"] for r in rows],device=device)
    query=torch.full((len(rows),t),-1,dtype=torch.long)
    for i,row in enumerate(rows):
        q=row["query"][:t]
        query[i,:len(q)]=torch.as_tensor(q,dtype=torch.long)
    return declare,query.to(device)


def read_slot(bank,valid,z,query,policy):
    active=query.ne(-1)
    if policy in ("A1","A4"):
        return torch.zeros_like(z)
    if policy=="A3":
        index=query.clamp_min(0)
        value=bank.gather(1,index[...,None].expand(*index.shape,bank.shape[-1]))
        good=active & valid.gather(2,index[...,None]).squeeze(-1)
        return torch.where(good[...,None],value,0.)
    if policy!="A2":
        raise ValueError(policy)
    # Each time row has its own strict past visibility; no current/target V token involved.
    score=torch.bmm(z.float(),bank.float().transpose(1,2))/math.sqrt(z.shape[-1])
    weight=score.masked_fill(~valid,-10000.).softmax(-1)
    weight=torch.where(valid&active[...,None],weight,0.)
    return torch.bmm(weight,bank.float()).to(z.dtype)


class Extended(Replica):
    def __init__(self,arm,seed=42):
        super().__init__("M3",seed)
        if arm not in {"A1","A2","A3"}:
            raise ValueError(arm)
        self.policy=arm
        with torch.no_grad():
            self.adapter=Adapter("torch")
        self.adapter.load_state_dict(torch.load(INIT,map_location="cpu",weights_only=True),strict=True)
        self.routes=None

    def full_update(self,h,route,policy):
        a=self.adapter
        z=a.dn(h)
        vals=projection(a.core,z,False)
        y,_=differentiable_scan(*vals)
        if policy in ("A1","A4"):
            got=torch.zeros_like(z)
        else:
            decl,query=route
            bank=z.gather(1,decl.clamp(0,z.shape[1]-1)[...,None].expand(-1,-1,z.shape[-1]))
            visible=(decl[:,None,:] >= 0) & (
                decl[:,None,:] < torch.arange(z.shape[1],device=z.device)[None,:,None])
            got=read_slot(bank,visible,z,query,policy)
        update=a.combine(z,y.flatten(-2),got).to(h.dtype)
        return h + (a.alpha * update).to(h.dtype)

    @contextmanager
    def install(self,route,policy):
        def hook(_,args,out):
            return torch.cat((out[:,:1],self.full_update(out[:,1:],route,policy)),1)
        handle=self.base.linear.register_forward_hook(hook)
        try:
            yield
        finally:
            handle.remove()

    def forward(self,x,p,s,aux=False,return_hidden=False):
        if self.routes is None:
            raise ValueError("Missing causal teacher-forced route")
        with self.install(self.routes,self.policy):
            return super().forward(x,p,s,aux,return_hidden)


class Incremental(KVDecoder):
    def __init__(self,network,policy):
        super().__init__(network.base)
        self.adapter=network.adapter
        self.policy=policy
        self.tracker=GrammarTrack()
        self.parsers=[]
        self.ssm=self.bank=self.valid=None

    def __call__(self,tokens,prop,sym):
        from mask30 import Prefix
        b=len(tokens)
        if self.index==0:
            self.parsers=[Prefix(self.tracker.grammar) for _ in range(b)]
            like=self.base.pos_emb
            self.ssm=like.new_zeros((b,4,32,16),dtype=torch.float32)
            if self.policy!="A1":
                self.bank=like.new_zeros((b,self.tracker.slots,128))
                self.valid=torch.zeros((b,self.tracker.slots),device=like.device,dtype=torch.bool)
        words=tokens[:,-1].tolist()
        ev=[]
        for parser,word in zip(self.parsers,words,strict=True):
            if self.index and word==BOS:
                # C0 may sample a reserved token. Keep the raw output and disable addressing.
                parser.phase="unknown"
                ev.append(Event("unknown",self.index,parser.n))
            else:
                ev.append(self.tracker.event(parser,word,self.index,strict=False))
        a=self.adapter

        def fuse(_,args,hidden):
            # At index 1, P46 fills the two conditioning KV entries internally.
            # Only the following real BOS/action has an adapter event.
            if self.index==0:
                return hidden
            z=a.dn(hidden)
            y,self.ssm=a.core_sequence(z,self.ssm)
            if self.bank is None:
                got=torch.zeros_like(z)
            else:
                q=torch.as_tensor([e.query for e in ev],device=z.device)[:,None]
                got=read_slot(self.bank,self.valid[:,None,:],z,q,self.policy)
                written=[(j,e.write) for j,e in enumerate(ev) if e.write>=0]
                if written:
                    rows,slots=zip(*written,strict=True)
                    self.bank[rows,slots]=z[rows,0]
                    self.valid[rows,slots]=True
            return hidden+a.alpha*a.combine(z,y,got)

        handle=self.base.linear.register_forward_hook(fuse)
        try:
            return super().__call__(tokens,prop,sym)
        finally:
            handle.remove()


def model_for(arm, device, state=None):
    if arm in HIST:
        model=Replica("M3",42)
        state=HIST[arm]
    else:
        model=Extended("A3" if arm=="A4" else arm)
    if state is not None:
        model.load_state_dict(torch.load(state,map_location="cpu",weights_only=True),strict=True)
    return model.to(device)


def decoder(model,arm):
    if arm in HIST:
        return KVDecoder(model.base)
    from recurrence import make_backend
    model.adapter.backend=make_backend("cuda")
    return Incremental(model,arm)
