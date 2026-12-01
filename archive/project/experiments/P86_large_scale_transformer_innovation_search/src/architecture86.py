"""Keep the dual MatterGPT streams, extending an identical full and incremental recurrence."""
import math
import torch
from torch import nn
from torch.nn import functional as F

from architecture85 import build as build_control, Transfer, genx
from kv import KVDecoder
from mtp45 import loss as original_loss, ce
from modules86 import (RoleGroup,DcaRole,AttentionResidual,WideSub,HiResBlock,
    NormTransfer,ActivationTransfer,Filter,EngramLookup,gain,zero_linear,relu_at_zero)
from data45 import STOI

AUX_METHODS=("AdaMTP","MTPCurriculumForward","MTPCurriculumReverse","FSP")
WIDE=("mHC","VWN","HyperConnections")
ARCHES=("DepthAttention","M3Former","DCA","mHC","HiRes","VWN","AttnRes",
        "SATFormer","Differential","MBF","DyT","xIELU","Engram","HyperConnections","MegaEMA","SquaredReLU")

class Network(Transfer):
    def install(self,method):
        self.method=method
        self.enabled=True
        d=self.config.n_embd
        heads=self.config.n_head
        self.adapters=nn.ModuleList()
        for branch in (self.blocks_1,self.blocks_2):
            sites=nn.ModuleList()
            for i,layer in enumerate(branch):
                m=nn.Module()
                if method=="M3Former" and i:
                    m.mixer=RoleGroup(d,i+1,4)
                    m.knorm=nn.LayerNorm(d)
                    m.vnorm=nn.LayerNorm(d)
                    m.knorm.load_state_dict(layer.ln1.state_dict(),strict=True)
                    m.vnorm.load_state_dict(layer.ln1.state_dict(),strict=True)
                elif method=="DCA":
                    m.readers=nn.ModuleList(DcaRole(d,2*i+1) for _ in range(3))
                    m.feed=DcaRole(d,2*i+2)
                elif method=="AttnRes":
                    m.attention=AttentionResidual(d)
                    m.feed=AttentionResidual(d)
                elif method=="DepthAttention" and i:
                    m.gain=gain()
                elif method=="SATFormer" and i:
                    m.gate=zero_linear(d,heads)
                elif method=="Differential":
                    m.q2=nn.Linear(d,d,bias=False)
                    m.k2=nn.Linear(d,d,bias=False)
                    m.lambdas=nn.Parameter(torch.randn(4,d//heads)*.1)
                    m.gain=gain()
                    m.norm=nn.Parameter(torch.ones(d//heads))
                elif method in WIDE:
                    groups,live=(3,2) if method=="VWN" else (2,1)
                    m.attention=WideSub(groups,live,groups*(d//live),method,2*i)
                    m.feed=WideSub(groups,live,groups*(d//live),method,2*i+1)
                    if i==0 and method=="VWN":
                        m.embedding=zero_linear(d,d//live)
                elif method=="HiRes" and i%4==0:
                    m.wide=HiResBlock(d)
                elif method=="DyT":
                    m.norm1=NormTransfer(layer.ln1)
                    m.norm2=NormTransfer(layer.ln2)
                elif method in ("xIELU","SquaredReLU"):
                    m.activation=ActivationTransfer(method)
                elif method in ("MBF","MegaEMA"):
                    m.filter=Filter(d,heads,method)
                elif method=="Engram" and i in (1,5):
                    m.lookup=EngramLookup(d)
                sites.append(m)
            self.adapters.append(sites)
        if method=="M3Former":
            self.adapters.append(nn.ModuleList(RoleGroup(d,len(branch)+1,1) for branch in (self.blocks_1,self.blocks_2)))
        if method=="DCA":
            self.adapters.append(nn.ModuleList(DcaRole(d,2*len(branch)+1) for branch in (self.blocks_1,self.blocks_2)))
        if method=="AttnRes":
            self.adapters.append(nn.ModuleList(AttentionResidual(d) for _ in (0,1)))

    def norm(self,layer,m,which,x):
        normal=(layer.ln1 if which==1 else layer.ln2)(x)
        if self.enabled and self.method=="DyT":
            normal=(m.norm1 if which==1 else m.norm2)(x,normal)
        return normal

    def ffn(self,layer,m,x):
        z=self.norm(layer,m,2,x)
        if self.enabled and hasattr(m,"activation"):
            z=layer.mlp[0](z)
            z=m.activation(z,layer.mlp[1](z))
            return layer.mlp[3](layer.mlp[2](z))
        return layer.mlp(z)

    def attn(self,q,k,v,index,cache,position,drop):
        if cache is None:
            return F.scaled_dot_product_attention(q,k,v,dropout_p=drop,is_causal=True)
        if index not in cache.storage:
            dims=(q.shape[0],q.shape[1],self.block_size+1,k.shape[-1])
            cache.storage[index]=(k.new_empty(dims),v.new_empty(dims))
        kk,vv=cache.storage[index]
        kk[:,:,position:position+1].copy_(k)
        vv[:,:,position:position+1].copy_(v)
        return F.scaled_dot_product_attention(q,kk[:,:,:position+1],vv[:,:,:position+1],is_causal=False)

    def differential(self,z,q,k,v,m,a,cache,index,pos,drop,i):
        _,_,_,_=q.shape
        if cache is None:
            o1=self.attn(q,k,v,index,None,pos,drop)
            q2,k2=(self.split(layer(z),a.n_head) for layer in (m.q2,m.k2))
            o2=self.attn(q2,k2,v,index,None,pos,drop)
        else:
            o1=self.attn(q,k,v,index,cache,pos,0.)
            q2,k2=(self.split(layer(z),a.n_head) for layer in (m.q2,m.k2))
            if index not in cache.secondary:
                cache.secondary[index]=k2.new_empty(cache.storage[index][0].shape)
            k2buf=cache.secondary[index]
            k2buf[:,:,pos:pos+1].copy_(k2)
            vb=cache.storage[index][1]
            o2=F.scaled_dot_product_attention(q2,k2buf[:,:,:pos+1],vb[:,:,:pos+1],is_causal=False)
        target=.8-.6*math.exp(-.3*i)
        l1,l2,l3,l4=m.lambdas.float()
        scale=(l1*l2).sum().exp()-(l3*l4).sum().exp()+target
        mix=(o1.float()-scale*o2.float())
        mix=F.rms_norm(mix,(mix.shape[-1],),m.norm)*(1-target)
        return o1+m.gain*(mix.to(o1.dtype)-o1)

    def transmit(self,h,layers,stream,cache=None,pos=None,ids=None):
        raw=[h]
        deltas=[h]
        values=[]
        method=self.method if self.enabled else ""
        if method in ("mHC","HyperConnections"):
            state=torch.stack((h,h),dim=-2)
        elif method=="VWN":
            a,b=h.chunk(2,dim=-1)
            state=torch.stack((a,b,self.adapters[stream][0].embedding(h)),dim=-2)
        elif method=="HiRes":
            state=(h,torch.zeros_like(h))
        for i,(layer,m) in enumerate(zip(layers,self.adapters[stream],strict=True)):
            local=cache.locals.setdefault((stream,i),{}) if cache else None
            if method in WIDE:
                pre,post,persist=m.attention.coefs(state)
                h=m.attention.read(state,pre)
            elif method=="HiRes" and i%4==0:
                hi_block=m.wide
                starting=hi_block.begin(state)
                h=starting
            if method=="Engram" and hasattr(m,"lookup"):
                h=m.lookup(h,ids,local)
            a=layer.attn
            z=self.norm(layer,m,1,h)
            carry=h
            if method=="M3Former" and i:
                r1,r2,r3,carry=m.mixer(h,raw)
                q,k,v=a.query(layer.ln1(r1)),a.key(m.knorm(r2)),a.value(m.vnorm(r3))
            elif method=="DCA":
                q,k,v=(f(layer.ln1(r(h,deltas))) for f,r in zip((a.query,a.key,a.value),m.readers,strict=True))
            elif method=="AttnRes":
                z=layer.ln1(m.attention(h,deltas))
                q,k,v=a.query(z),a.key(z),a.value(z)
            else:
                q,k,v=a.query(z),a.key(z),a.value(z)
            q,k,v=(self.split(x,a.n_head) for x in (q,k,v))
            if method=="DepthAttention":
                if i:
                    src=[values[j] for j in range(0,i,len(layers)//2)]+[(k,v)]
                    weights=torch.stack([(q*key).float().sum(-1)/math.sqrt(q.size(-1)) for key,_ in src]).softmax(0).to(v.dtype)
                    mixed=sum(w.unsqueeze(-1)*val for w,(_,val) in zip(weights,src,strict=True))
                    v=v+m.gain*(mixed-v)
                values.append((k,v))
            elif method=="SATFormer":
                if i==0:
                    values.append(v)
                else:
                    w=relu_at_zero(m.gate(z)).transpose(1,2).unsqueeze(-1)
                    v=v+w*values[0]
            drop=a.attn_drop.p if self.training else 0.
            if method=="Differential":
                y=self.differential(z,q,k,v,m,a,cache,(stream,i),pos,drop,i)
            else:
                y=self.attn(q,k,v,(stream,i),cache,pos,drop)
            y=y.transpose(1,2).contiguous().reshape_as(h)
            if method in ("MBF","MegaEMA"):
                y=m.filter(y,local)
            f=a.resid_drop(a.proj(y))
            if method in WIDE:
                state=m.attention.write(state,f,post,persist)
                pre,post,persist=m.feed.coefs(state)
                h=m.feed.read(state,pre)
                state=m.feed.write(state,self.ffn(layer,m,h),post,persist)
                h=state[:,:,:m.feed.live].flatten(-2)
            else:
                h=carry+f
                if method=="DCA":
                    deltas.append(f)
                    g=self.ffn(layer,m,m.feed(h,deltas))
                    deltas.append(g)
                elif method=="AttnRes":
                    deltas.append(f)
                    g=self.ffn(layer,m,m.feed(h,deltas))
                    deltas.append(g)
                else:
                    g=self.ffn(layer,m,h)
                h=h+g
            if method=="HiRes" and ((i+1)%4==0 or i+1==len(layers)):
                state=hi_block.finish(state,starting,h)
                h=state[0]
            raw.append(h)
        if method=="M3Former":
            return self.adapters[-1][stream](h,raw)[0]
        if method in ("DCA","AttnRes"):
            return self.adapters[-1][stream](h,deltas)
        return h

    def run_stream(self,h,layers,branch):
        return self.transmit(h,layers,branch,ids=self.prompt_ids)

    def forward(self,x,targets=None,prop=None,sym=None):
        if self.method=="Engram" and self.enabled:
            prefix=F.pad(x+1,(3,0))
            self.prompt_ids=torch.stack((prefix[:,2:],prefix[:,1:-1],prefix[:,:-2]),dim=-1)
        else:
            self.prompt_ids=None
        try:
            return super().forward(x,targets,prop,sym)
        finally:
            self.prompt_ids=None

class Cache(KVDecoder):
    def __init__(self,base):
        super().__init__(base)
        self.locals={}
        self.secondary={}
        self.last_ids=None

    def streams(self,h,s,position):
        x=self.last_ids if position else None
        h=self.base.transmit(h,self.base.blocks_1,0,self,position,ids=x)
        s=self.base.transmit(s,self.base.blocks_2,1,self,position,ids=x)
        return self.base.head(self.base.ln_f(self.base.linear(torch.cat((h,s),dim=-1))))

    def __call__(self,tokens,prop,sym):
        if self.base.method=="Engram" and self.base.enabled:
            a=tokens[:,-3:]+1
            self.last_ids=F.pad(a,(3-a.shape[1],0)).flip(1).unsqueeze(1)
        return super().__call__(tokens,prop,sym)

def build(method):
    if method in ("MLE","K2"):
        return build_control(method)
    m=build_control("MLE")
    m.method86=method
    if method in AUX_METHODS:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(860031)
            dim=m.base.config.n_embd
            n=len(STOI)
            count=2 if method!="FSP" else 1
            if method.startswith("MTPCurriculum") or method=="FSP":
                m.extra.extend(nn.Linear(dim,n) for _ in range(count))
            else:
                m.extra.extend(nn.Sequential(nn.Linear(dim,dim),nn.GELU(),nn.Linear(dim,n)) for _ in range(count))
        m.step=1
        m.max_steps=2000
        return m
    if method not in ARCHES:
        raise KeyError(method)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(860031)
        x=Network(m.base.config)
        x.load_state_dict(m.base.state_dict(),strict=True)
        x.install(method)
    m.base=x
    return m

def cache_for(base):
    return Cache(base) if isinstance(base,Network) else KVDecoder(base)

def extra_names(model):
    return [n for n,_ in model.named_parameters() if n.startswith(("base.adapters.","extra."))]

def training_stage(m,step,limit,depths=None):
    m.step,m.max_steps=step,limit
    m.current_depths=depths

def aux_metrics(m,x,y,p,s,swap):
    method=getattr(m,"method86",None)
    if method not in AUX_METHODS:
        value,parts=original_loss(m,x,y,p,s,swap)
        n=int(y[:,1:].ne(-100).sum()) if m.k==2 else 0
        return value,parts,n
    z,_,h=m(x,p,s,return_hidden=True)
    nll=ce(z,y)
    if method=="FSP":
        assume=y.ne(-100)
        bow=F.one_hot(y.clamp_min(0),len(STOI)).float()*assume.unsqueeze(-1)
        suffix=bow.flip(1).cumsum(1).flip(1)
        future=F.pad(suffix[:,1:],(0,0,0,1))
        count=future.sum(-1)
        eligible=assume & count.gt(0)
        term=F.binary_cross_entropy_with_logits(m.extra[0](h).float(),future.gt(0).float(),reduction="none").mean(-1)
        val=(term*eligible).sum()/eligible.sum().clamp_min(1)
        return nll+.5*val,(nll,val),int(eligible.sum())
    warm=getattr(m,"warm_only",False)
    if warm:
        h=h.detach()
    if method=="AdaMTP":
        limits=getattr(m,"current_depths",None)
        if limits is None:
            limits=torch.full_like(y,3)
        weights=(.5,.5)
    else:
        # Forward decreases the NTP emphasis; Reverse moves it in the other direction.
        stage=min(3,1+(m.step-1)*3//m.max_steps)
        depth=stage if method.endswith("Forward") else 4-stage
        limits=torch.full_like(y,depth)
        weights=(1.,1.)
    values=[]
    n=0
    for offset,w,head in zip((2,3),weights,m.extra,strict=True):
        targets=F.pad(y[:,offset-1:],(0,offset-1),value=-100)
        valid=targets.ne(-100)&limits.ge(offset)
        if bool(valid.any()):
            p=head(h)
            current=ce(p,targets.masked_fill(~valid,-100))
            values.append(w*current)
            n+=int(valid.sum())
    val=sum(values) if values else nll.new_zeros(())
    objective=val if warm else ((nll+val)/(1+len(values)) if method.startswith("MTPCurriculum") else nll+val)
    return objective,(nll,val),n
