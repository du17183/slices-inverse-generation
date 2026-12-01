"""Single-component MatterGPT transplants with one causal operator for full and cached execution."""
from copy import deepcopy
import math

import torch
from torch import nn
from torch.nn import functional as F

from architecture85 import Transfer
from architecture86 import build as baseline
from kv import KVDecoder

ATTENTION={"QKNorm","TalkingHeads","Sigmoid"}
POSITION={"ALiBi","FIRE","CoPE","RoPE"}
FFN={"SwiGLU","GEGLU","SwitchMoE","FineSharedMoE","DenseExperts"}
NORM={"NormFormer","SandwichLN","LayerScale"}

class LowRankTokenEmbedding(nn.Module):
    def __init__(self,weight,rank=64):
        super().__init__()
        rows,d=weight.shape
        u,s,v=torch.linalg.svd(weight.detach().float(),full_matrices=False)
        self.codes=nn.Embedding(rows,rank)
        self.read=nn.Linear(rank,d,bias=False)
        self.codes.weight.data.copy_(u[:,:rank]*s[:rank])
        self.read.weight.data.copy_(v[:rank].T)

    def forward(self,ids):
        return self.read(self.codes(ids))

class SliceExpert(nn.Module):
    def __init__(self,source,left,right,has_bias=False):
        super().__init__()
        width=right-left
        size=source[0].in_features
        self.wi=nn.Linear(size,width)
        self.wo=nn.Linear(width,size,bias=has_bias)
        self.wi.load_state_dict(dict(weight=source[0].weight[left:right].detach().clone(),
                                    bias=source[0].bias[left:right].detach().clone()))
        self.wo.weight.data.copy_(source[2].weight[:,left:right].detach())
        if has_bias:
            self.wo.bias.data.copy_(source[2].bias.detach())

    def forward(self,x):
        return self.wo(F.gelu(self.wi(x)))

class RoutedFFN(nn.Module):
    def __init__(self,mlp,method):
        super().__init__()
        self.method=method
        d=mlp[0].in_features
        h=mlp[0].out_features
        self.dropout=deepcopy(mlp[3])
        self.router=nn.Linear(d,4,bias=False)
        nn.init.normal_(self.router.weight,std=.001)
        if method=="FineSharedMoE":
            self.grouped=True
            self.shared=SliceExpert(mlp,0,h//2,has_bias=True)
            self.experts=nn.ModuleList([SliceExpert(mlp,h//2+h//4*(i//2),h//2+h//4*(i//2+1)) for i in range(4)])
        else:
            self.grouped=False
            self.experts=nn.ModuleList([SliceExpert(mlp,0,h,has_bias=True) for _ in range(4)])

    def forward(self,x):
        z=x.reshape(-1,x.shape[-1])
        raw=self.router(z).float()
        if self.method=="DenseExperts":
            prob=raw.softmax(-1)
            o=sum(e(z)*prob[:,i:i+1].to(z.dtype) for i,e in enumerate(self.experts))
            return self.dropout(o.reshape_as(x)),None,None
        rv=raw.reshape(len(z),2,2) if self.grouped else raw[:,None,:]
        dist=rv.softmax(-1)
        order=dist.argmax(-1)
        masks=F.one_hot(order,dist.shape[-1]).to(dist.dtype)
        load=masks.float().mean(dim=0)
        balance=(load*dist.mean(dim=0)).sum(-1).mean()*dist.shape[-1]
        o=self.shared(z) if self.grouped else None
        for i,e in enumerate(self.experts):
            g,j=divmod(i,2) if self.grouped else (0,i)
            ids=torch.nonzero(order[:,g]==j,as_tuple=True)[0]
            if not ids.numel():
                continue
            y=e(z.index_select(0,ids))
            gain=dist[:,g,j].index_select(0,ids)
            y=y*(1+gain-gain.detach()).to(y.dtype)[:,None]
            if o is None:
                o=y.new_zeros(z.shape)
            o=o.index_add(0,ids,y)
        return self.dropout(o.reshape_as(x)),balance,dict(load=load.reshape(-1),entropy=(-dist*dist.clamp_min(1e-20).log()).sum(-1).mean(),
                                                         prob=dist.mean(dim=0).reshape(-1),drops=torch.zeros((),device=x.device))

class BlockExtra(nn.Module):
    def __init__(self,layer,method,i):
        super().__init__()
        self.kind=method
        d=layer.ln1.normalized_shape[0]
        h=layer.attn.n_head
        late=i>=6
        if method=="QKNorm":
            self.mix=nn.Parameter(torch.zeros(()))
            self.log_temp=nn.Parameter(torch.full((h,), math.log(8.)))
        if method=="TalkingHeads" and late:
            self.pre=nn.Parameter(torch.eye(h))
            self.post=nn.Parameter(torch.eye(h))
        if method=="Sigmoid" and late:
            self.sig_mix=nn.Parameter(torch.zeros(()))
        if method in ("GEGLU","SwiGLU") and late:
            hid=layer.mlp[0].out_features
            self.value_gate=nn.Linear(d,hid)
            nn.init.zeros_(self.value_gate.weight)
            nn.init.ones_(self.value_gate.bias)
            if method=="SwiGLU":
                self.act_mix=nn.Parameter(torch.zeros(()))
        if method in ("SwitchMoE","FineSharedMoE","DenseExperts") and i==7:
            self.router=RoutedFFN(layer.mlp,method)
            layer.mlp=nn.Identity()
        if method in ("NormFormer","SandwichLN"):
            self.attn_norm=nn.LayerNorm(d)
            self.attn_mix=nn.Parameter(torch.zeros(()))
            gate=layer.mlp[0].out_features if method=="NormFormer" else d
            self.feed_norm=nn.LayerNorm(gate)
            self.feed_mix=nn.Parameter(torch.zeros(()))
            if method=="NormFormer":
                self.head_scale=nn.Parameter(torch.ones(h))
        if method=="LayerScale":
            self.attn_channel=nn.Parameter(torch.ones(d))
            self.feed_channel=nn.Parameter(torch.ones(d))
        if method=="ALiBi":
            self.rel_gain=nn.Parameter(torch.zeros(h))
            self.register_buffer("slopes",torch.pow(2.,-8*torch.arange(1,h+1,dtype=torch.float32)/h),persistent=False)
        if method=="FIRE" and late:
            self.fire=nn.Sequential(nn.Linear(1,32),nn.ReLU(),nn.Linear(32,h))
            nn.init.zeros_(self.fire[-1].weight)
            nn.init.zeros_(self.fire[-1].bias)
        if method=="CoPE" and i==7:
            self.poses=nn.Parameter(torch.zeros(h,d//h,64))
        if method=="RoPE":
            self.rope_alpha=nn.Parameter(torch.zeros(()))
            self.register_buffer("rates",torch.pow(10000.,-torch.arange(0,d//h,2,dtype=torch.float32)/(d//h)),persistent=False)
        if method=="CausalMoD" and i in (5,7):
            self.mod=nn.Linear(d,1)
            nn.init.normal_(self.mod.weight,std=.02)
            nn.init.constant_(self.mod.bias,.08)
        if method=="RecurrentDepth" and i==7:
            self.recurrence=nn.Parameter(torch.zeros(()))

def changed(base,delta,mix):
    return base+mix.to(base.dtype)*(delta-base)

class Model90(Transfer):
    def install(self,method):
        self.method=method
        self.adapters=nn.ModuleList([nn.ModuleList([BlockExtra(layer,method,i)
                for i,layer in enumerate(blocks)]) for blocks in (self.blocks_1,self.blocks_2)])
        self.router_losses=[]
        self.train_metrics=[]
        self.last_route={}
        self.capture=None
        if method=="FactorEmb":
            self.tok_emb=LowRankTokenEmbedding(self.tok_emb.weight)
        elif method=="TieHead":
            self.tie=nn.Parameter(torch.zeros(()))

    def out(self,a,b):
        h=self.ln_f(self.linear(torch.cat((a,b),dim=-1)))
        plain=self.head(h)
        return changed(plain,F.linear(h,self.tok_emb.weight),self.tie) if hasattr(self,"tie") else plain

    def forward(self,x,targets=None,prop=None,sym=None):
        b,t=x.shape
        assert 0<t<=self.block_size
        h=self.drop(self.tok_emb(x)+self.pos_emb[:,:t]+self.type_emb(torch.ones_like(x)))
        typ=x.new_zeros((b,1))
        prop=self.prop_nn(prop.unsqueeze(1) if prop.ndim==2 else prop)+self.type_emb(typ)
        sym=self.sym_nn(sym).unsqueeze(1)+self.type_emb(typ+2)
        self.last_route={}
        a=self.stream(torch.cat((prop,h),dim=1),self.blocks_1,0)
        b=self.stream(torch.cat((sym,h),dim=1),self.blocks_2,1)
        z=self.out(a,b)[:,1:]
        loss=F.cross_entropy(z.reshape(-1,z.shape[-1]),targets.reshape(-1)) if targets is not None else None
        return z,loss,[None]*(len(self.blocks_1)+len(self.blocks_2)),h

    def active_parameters(self,total):
        for blocks in self.adapters:
            for e in blocks:
                if not hasattr(e,"router"):
                    continue
                router=e.router
                if router.method=="DenseExperts":
                    continue
                discard=router.experts[0] if router.grouped else router.experts[0]
                n=2 if router.grouped else 3
                total-=n*sum(p.numel() for p in discard.parameters())
        return total

    def stream(self,h,layers,stream,cache=None,pos=None):
        for i,(layer,ex) in enumerate(zip(layers,self.adapters[stream],strict=True)):
            if self.capture is not None:
                self.capture[f"{stream}.{i}/in_rms"]=float(h.detach().float().square().mean().sqrt())
            old=h
            h=self.block(h,layer,ex,(stream,i),cache,pos)
            if hasattr(ex,"recurrence"):
                again=self.block(h,layer,ex,(stream,8),cache,pos)
                h=changed(h,again,ex.recurrence)
            if self.capture is not None:
                self.capture[f"{stream}.{i}/residual_rms"]=float((h.detach()-old.detach()).float().square().mean().sqrt())
        return h

    def block(self,h,layer,e,key,cache,pos):
        a=layer.attn
        z=layer.ln1(h)
        gate=None
        selected=None
        if hasattr(e,"mod"):
            logits=e.mod(z).float().squeeze(-1)
            selected=logits>0.
            if pos in (None,0):
                selected[:,0]=True
            prob=logits.sigmoid()
            gate=(selected.to(prob.dtype)*(1+prob-prob.detach())).to(z.dtype)
            if self.training:
                self.router_losses.append((prob.mean()-.5).square())
                self.train_metrics.append(dict(active=selected.float().mean(),prob=prob.mean(),drops=torch.zeros((),device=h.device)))
            if cache is None:
                self.last_route[str(key)]=selected.detach().cpu()
            if cache is not None:
                cache.active_fraction.append(float(selected.float().mean()))
        if selected is None:
            q,k,v=(self.split(x(z),a.n_head) for x in (a.query,a.key,a.value))
        else:
            ids=torch.nonzero(selected.reshape(-1),as_tuple=True)[0]
            taken=z.reshape(-1,z.shape[-1]).index_select(0,ids)
            def projection(f):
                aa=f(taken)
                b=aa.new_zeros((z.shape[0]*z.shape[1],aa.shape[-1]))
                return self.split(b.index_copy(0,ids,aa).reshape_as(z),a.n_head)
            q,k,v=map(projection,(a.query,a.key,a.value))
        if hasattr(e,"mix"):
            tau=e.log_temp.exp().clamp(0.01,100.).to(q.dtype)[None,:,None,None]
            q=changed(q,F.normalize(q.float(),dim=-1).to(q.dtype)*tau,e.mix)
            k=changed(k,F.normalize(k.float(),dim=-1).to(k.dtype)*math.sqrt(k.shape[-1]),e.mix)
        if hasattr(e,"rope_alpha"):
            t=torch.arange(q.shape[-2],device=q.device) if pos is None else torch.tensor([pos],device=q.device)
            theta=e.rope_alpha*e.rates[None,:]*t[:,None]
            def rotary(x):
                even,odd=x[...,::2],x[...,1::2]
                cos,sin=theta.cos().to(x.dtype),theta.sin().to(x.dtype)
                return torch.stack((even*cos-odd*sin,even*sin+odd*cos),dim=-1).flatten(-2)
            q,k=rotary(q),rotary(k)
        key_selected=selected
        if cache is not None:
            if key not in cache.storage:
                cache.storage[key]=(k.new_empty((k.shape[0],a.n_head,self.block_size+1,k.shape[-1])),
                                    v.new_empty((v.shape[0],a.n_head,self.block_size+1,v.shape[-1])))
            kb,vb=cache.storage[key]
            kb[:,:,pos:pos+1].copy_(k)
            vb[:,:,pos:pos+1].copy_(v)
            k,v=kb[:,:,:pos+1],vb[:,:,:pos+1]
            if selected is not None:
                if key not in cache.key_active:
                    cache.key_active[key]=torch.zeros((len(z),self.block_size+1),device=z.device,dtype=torch.bool)
                cache.key_active[key][:,pos:pos+1]=selected
                key_selected=cache.key_active[key][:,:pos+1]
                if not bool(selected.any()):
                    return h
        if self.capture is not None:
            self.capture[f"{key}/q_norm"]=float(q.detach().float().norm(dim=-1).mean())
            self.capture[f"{key}/k_norm"]=float(k.detach().float().norm(dim=-1).mean())
            if hasattr(e,"log_temp"):
                self.capture[f"{key}/temperature"]=e.log_temp.detach().float().exp().tolist()
        attn=self.attention(q,k,v,a,e,key,pos,key_selected)
        if hasattr(e,"head_scale"):
            attn=attn*e.head_scale.to(attn.dtype)[None,:,None,None]
        y=a.resid_drop(a.proj(attn.transpose(1,2).contiguous().reshape_as(h)))
        if hasattr(e,"attn_norm"):
            y=changed(y,e.attn_norm(y),e.attn_mix)
        if hasattr(e,"attn_channel"):
            y=y*e.attn_channel.to(y.dtype)
        if gate is not None:
            y=y*gate.unsqueeze(-1)
        h=h+y
        z=layer.ln2(h)
        if hasattr(e,"router"):
            ff,aux,stats=e.router(z)
            if aux is not None and self.training:
                self.router_losses.append(aux)
                self.train_metrics.append(stats)
            if stats is not None and self.capture is not None:
                self.capture[f"{key}/routing"]={k:v.detach().float().tolist() for k,v in stats.items()}
                raw=e.router.router(z).float()
                no=raw.reshape(*raw.shape[:-1],2,2) if e.router.grouped else raw[:,:,None,:]
                self.last_route[str(key)]=no.argmax(-1).detach().cpu()
        elif gate is not None:
            ids=torch.nonzero(selected.flatten(),as_tuple=True)[0]
            small=layer.mlp(z.reshape(-1,z.shape[-1]).index_select(0,ids))
            ff=small.new_zeros((z.shape[0]*z.shape[1],z.shape[-1])).index_copy(0,ids,small).reshape_as(h)
            ff=ff*gate.unsqueeze(-1)
        elif hasattr(e,"value_gate"):
            raw=layer.mlp[0](z)
            act=layer.mlp[1](raw)
            if hasattr(e,"act_mix"):
                act=changed(act,F.silu(raw),e.act_mix)
            ff=layer.mlp[3](layer.mlp[2](act*e.value_gate(z)))
        elif self.method=="NormFormer":
            d=layer.mlp[1](layer.mlp[0](z))
            ff=layer.mlp[3](layer.mlp[2](changed(d,e.feed_norm(d),e.feed_mix)))
        else:
            ff=layer.mlp(z)
            if self.method=="SandwichLN":
                ff=changed(ff,e.feed_norm(ff),e.feed_mix)
        if hasattr(e,"feed_channel"):
            ff=ff*e.feed_channel.to(ff.dtype)
        return h+ff

    def attention(self,q,k,v,a,e,key,pos,keys):
        d=q.shape[-1]
        drop=a.attn_drop.p if self.training else 0.
        uses_math=any(hasattr(e,attr) for attr in ("pre","sig_mix","poses")) or self.capture is not None
        uses_bias=hasattr(e,"rel_gain") or hasattr(e,"fire")
        if not uses_math and not uses_bias and keys is None:
            return F.scaled_dot_product_attention(q,k,v,dropout_p=drop,is_causal=pos is None)
        qi=torch.arange(q.shape[-2],device=q.device) if pos is None else torch.tensor([pos],device=q.device)
        kj=torch.arange(k.shape[-2],device=q.device)
        gap=qi[:,None]-kj[None,:]
        allow=(gap>=0)[None,None,:,:]
        if keys is not None:
            allow=allow&keys[:,None,None,:]
        if hasattr(e,"rel_gain"):
            bias=-(e.slopes*e.rel_gain)[None,:,None,None]*gap.clamp_min(0)[None,None,:,:]
        elif hasattr(e,"fire"):
            # FIRE's log-scaled position ratio normalized by query position.
            x=torch.log1p(gap.clamp_min(0).float())/torch.log1p(qi.clamp_min(16).float())[:,None]
            bias=e.fire(x[...,None]).permute(2,0,1)[None]
        else:
            bias=None
        if not uses_math:
            t=allow if bias is None else bias.to(q.dtype).masked_fill(~allow,-torch.inf)
            return F.scaled_dot_product_attention(q,k,v,attn_mask=t,dropout_p=drop,is_causal=False)
        raw=(q @ k.transpose(-2,-1))/math.sqrt(d)
        if hasattr(e,"pre"):
            raw=torch.einsum("ij,bjts->bits",e.pre.to(raw.dtype),raw)
        if hasattr(e,"poses"):
            r=(raw.float().masked_fill(~allow,-torch.inf).sigmoid().flip(-1).cumsum(-1).flip(-1)).clamp(0,e.poses.shape[-1]-1)
            left=r.floor().long()
            right=(left+1).clamp_max(e.poses.shape[-1]-1)
            pos_logits=torch.einsum("bhtd,hdr->bhtr",q,e.poses.to(q.dtype))
            b=torch.lerp(pos_logits.gather(-1,left).float(),pos_logits.gather(-1,right).float(),r-left)
            raw=raw+b.to(raw.dtype)
        if bias is not None:
            raw=raw+bias.to(raw.dtype)
        raw=raw.masked_fill(~allow,-torch.inf)
        p=raw.float().softmax(-1)
        if self.capture is not None:
            z=p.detach()
            v1=z.flatten(2)
            normalized=F.normalize(v1,dim=-1)
            corr=EMAIL_REDACTED(-1,-2)
            off=(corr.sum((-2,-1))-corr.shape[-1])/(corr.shape[-1]*(corr.shape[-1]-1))
            self.capture[f"{key}/attention"]=dict(normalized_head_similarity=float(off.mean()),entropy=float(-(z*z.clamp_min(1e-30).log()).sum(-1).mean()),
                                                 condition_mass=float(z[...,1:,0].mean()))
        if hasattr(e,"sig_mix"):
            baseline_length=(qi+1).float().log()[None,None,:,None]
            p=changed(p,(raw.float()-baseline_length).sigmoid(),e.sig_mix)
        if hasattr(e,"post"):
            p=torch.einsum("ij,bjts->bits",e.post,p)
        return F.dropout(p.to(v.dtype),drop,training=self.training)@v

class Cache90(KVDecoder):
    def __init__(self,base):
        super().__init__(base)
        self.key_active={}
        self.active_fraction=[]
    def streams(self,h,s,position):
        left=self.base.stream(h,self.base.blocks_1,0,self,position)
        right=self.base.stream(s,self.base.blocks_2,1,self,position)
        return self.base.out(left,right)

def build(method):
    m=baseline("K2" if method=="K2" else "MLE")
    if method in ("MLE","K2","Frozen"):
        return m
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(900129)
        base=Model90(m.base.config)
        base.load_state_dict(m.base.state_dict(),strict=True)
        base.install(method)
        m.base=base
    return m

def cache_for(base):
    return Cache90(base) if isinstance(base,Model90) else KVDecoder(base)
