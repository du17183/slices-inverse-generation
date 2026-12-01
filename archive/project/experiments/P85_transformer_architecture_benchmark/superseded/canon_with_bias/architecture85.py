"""Causal MatterGPT transfers with shared full-sequence and incremental operators."""
import torch
from torch import nn
from torch.nn import functional as F

from generate82 import genx
from arch46 import Replica
from model import MatterGPT
from kv import KVDecoder

ARCHES=("ResFormer","Canon","DenseFormer","GatedAttention")
CANON_WIDTH=4

class Transfer(MatterGPT):
    def install(self, method):
        self.method=method
        self.enabled=True
        sites=[]
        d=self.config.n_embd
        for branch in (self.blocks_1,self.blocks_2):
            modules=nn.ModuleList()
            for i,_ in enumerate(branch):
                m=nn.Module()
                if method=="ResFormer" and i:
                    m.mix=nn.Parameter(torch.tensor([1.,0.]))
                elif method=="Canon":
                    m.kernel=nn.Parameter(torch.zeros(3*d,1,CANON_WIDTH))
                    m.bias=nn.Parameter(torch.zeros(3*d))
                elif method=="DenseFormer":
                    initial=torch.zeros(i+2)
                    initial[-1]=1.
                    m.alpha=nn.Parameter(initial)
                elif method=="GatedAttention":
                    m.gate=nn.Linear(d,d)
                    nn.init.zeros_(m.gate.weight)
                    nn.init.zeros_(m.gate.bias)
                modules.append(m)
            sites.append(modules)
        self.adapters=nn.ModuleList(sites)

    def projections(self, a, z, extra, state, incremental):
        q,k,v=a.query(z),a.key(z),a.value(z)
        if self.enabled and self.method=="Canon":
            p=torch.cat((q,k,v),dim=-1)
            raw=p.transpose(1,2).contiguous()
            if incremental:
                previous=state.get("canon")
                if previous is None:
                    previous=raw.new_zeros((len(raw),raw.shape[1],CANON_WIDTH-1))
                window=torch.cat((previous,raw),dim=-1)
                state["canon"]=window[:,:,1:]
                coeff=extra.kernel[:,0].to(raw.dtype)
                delta=(window*coeff).sum(dim=-1,keepdim=True)+extra.bias.to(raw.dtype)[None,:,None]
            else:
                delta=F.conv1d(F.pad(raw,(CANON_WIDTH-1,0)),extra.kernel,extra.bias,groups=raw.shape[1])
            q,k,v=(p+delta.transpose(1,2)).chunk(3,dim=-1)
        return q,k,v

    def values(self, v, extra, first):
        if self.enabled and hasattr(extra,"mix"):
            a,b=extra.mix.to(v.dtype)
            return a*v+b*first
        return v

    def attention_output(self, y, z, extra):
        b,_,t,_=y.shape
        flat=y.transpose(1,2).contiguous().reshape(b,t,-1)
        if self.enabled and hasattr(extra,"gate"):
            flat=flat*(2*extra.gate(z).sigmoid())
        return flat

    def aggregation(self, h, extra, history):
        history.append(h)
        if self.enabled and hasattr(extra,"alpha"):
            with torch.autocast(h.device.type,enabled=False):
                return torch.tensordot(extra.alpha.to(h.dtype),torch.stack(history),dims=1)
        return h

    def split(self,x,heads):
        b,t,d=x.shape
        return x.reshape(b,t,heads,d//heads).transpose(1,2)

    def run_stream(self,h,layers,branch):
        first=None
        history=[h]
        for layer,extra in zip(layers,self.adapters[branch],strict=True):
            a=layer.attn
            z=layer.ln1(h)
            q,k,v=self.projections(a,z,extra,None,False)
            q,k,v=(self.split(x,a.n_head) for x in (q,k,v))
            if first is None:
                first=v
            v=self.values(v,extra,first)
            y=F.scaled_dot_product_attention(q,k,v,dropout_p=a.attn_drop.p if self.training else 0.,is_causal=True)
            h=h+a.resid_drop(a.proj(self.attention_output(y,z,extra)))
            h=h+layer.mlp(layer.ln2(h))
            h=self.aggregation(h,extra,history)
        return h

    def forward(self,x,targets=None,prop=None,sym=None):
        b,t=x.shape
        if not 0<t<=self.block_size:
            raise ValueError("Causal context length exhausted")
        embed=self.drop(self.tok_emb(x)+self.pos_emb[:,:t]+self.type_emb(torch.ones_like(x)))
        typ=x.new_zeros((b,1))
        p=self.prop_nn(prop.unsqueeze(1) if prop.ndim==2 else prop)
        p+=self.type_emb(typ)
        s=self.sym_nn(sym).unsqueeze(1)
        s+=self.type_emb(typ+2)
        h=self.run_stream(torch.cat((p,embed),dim=1),self.blocks_1,0)
        s=self.run_stream(torch.cat((s,embed),dim=1),self.blocks_2,1)
        logits=self.head(self.ln_f(self.linear(torch.cat((h,s),dim=-1))))[:,1:]
        loss=F.cross_entropy(logits.reshape(-1,logits.shape[-1]),targets.reshape(-1)) if targets is not None else None
        return logits,loss,[None]*(len(self.blocks_1)+len(self.blocks_2)),embed

class TransferCache(KVDecoder):
    """Store only mixed K/V and Canon's three previous projected tokens."""
    def __init__(self,base):
        super().__init__(base)
        self.locals={}

    def stream(self,h,layers,branch,pos):
        base=self.base
        first=None
        history=[h]
        for i,(layer,extra) in enumerate(zip(layers,base.adapters[branch],strict=True)):
            a=layer.attn
            z=layer.ln1(h)
            key=(branch,i)
            local=self.locals.setdefault(key,{})
            q,k,v=base.projections(a,z,extra,local,True)
            q,k,v=(base.split(x,a.n_head) for x in (q,k,v))
            if first is None:
                first=v
            v=base.values(v,extra,first)
            if key not in self.storage:
                dims=(k.shape[0],a.n_head,self.get_block_size()+1,k.shape[-1])
                self.storage[key]=(k.new_empty(dims),v.new_empty(dims))
            kbuf,vbuf=self.storage[key]
            kbuf[:,:,pos:pos+1].copy_(k)
            vbuf[:,:,pos:pos+1].copy_(v)
            y=F.scaled_dot_product_attention(q,kbuf[:,:,:pos+1],vbuf[:,:,:pos+1],dropout_p=0.,is_causal=False)
            h=h+a.proj(base.attention_output(y,z,extra))
            h=h+layer.mlp(layer.ln2(h))
            h=base.aggregation(h,extra,history)
        return h

    def streams(self,h,s,position):
        h=self.stream(h,self.base.blocks_1,0,position)
        s=self.stream(s,self.base.blocks_2,1,position)
        return self.base.head(self.base.ln_f(self.base.linear(torch.cat((h,s),dim=-1))))

def build(method):
    replica=Replica("M3" if method=="K2" else "M1",42)
    if method in ARCHES:
        with torch.random.fork_rng(devices=[]):
            transferred=Transfer(replica.base.config)
            transferred.load_state_dict(replica.base.state_dict(),strict=True)
            transferred.install(method)
        replica.base=transferred
    return replica

def cache_for(base):
    return TransferCache(base) if isinstance(base,Transfer) else KVDecoder(base)

def extra_names(model):
    return [name for name,_ in model.named_parameters() if name.startswith(("base.adapters.","extra."))]
