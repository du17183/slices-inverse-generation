"""Multi-token causal processing with per-request transactional KV positions."""
import torch
from torch.nn import functional as F

class BlockCache:
    def __init__(self,model,prop,sym):
        if model.training or model.get_block_size()!=415 or hasattr(model,"modules_by_site"):
            raise ValueError("Expected frozen native MatterGPT in eval mode")
        self.m=model
        self.device=prop.device
        self.n=len(prop)
        self.cap=model.get_block_size()+1+8
        self.next=[1]*self.n
        self.bank={}
        self.requests=0
        self.row_tokens=0
        self.init_calls=1
        t=torch.zeros((self.n,1),device=self.device,dtype=torch.long)
        p=model.prop_nn(prop[:,None])+model.type_emb(t)
        s=model.sym_nn(sym)[:,None]+model.type_emb(t+2)
        zero=t
        self.streams(p,s,zero,1,True)
        self.pending=None

    def layer(self,h,layer,key,pos,limit,straight):
        b,width,d=h.shape
        attn=layer.attn
        x=layer.ln1(h)
        def heads(z):
            return z.reshape(b,width,attn.n_head,d//attn.n_head).transpose(1,2)
        q,k,v=(heads(f(x)) for f in (attn.query,attn.key,attn.value))
        if key not in self.bank:
            shape=(b,attn.n_head,self.cap,d//attn.n_head)
            self.bank[key]=(k.new_zeros(shape),v.new_zeros(shape))
        kb,vb=self.bank[key]
        if straight:
            kb[:,:,limit-width:limit].copy_(k)
            vb[:,:,limit-width:limit].copy_(v)
        else:
            location=pos[:,None,:,None].expand_as(k)
            kb.scatter_(2,location,k)
            vb.scatter_(2,location,v)
        mask=None
        if width!=1 or not straight:
            visible=torch.arange(limit,device=self.device)[None,None,:]<=pos[:,:,None]
            mask=visible[:,None,:,:]
        h=h+attn.proj(F.scaled_dot_product_attention(q,kb[:,:,:limit],vb[:,:,:limit],
                                    attn_mask=mask,dropout_p=0.,is_causal=False).transpose(1,2).reshape_as(h))
        return h+layer.mlp(layer.ln2(h))

    def streams(self,h,s,pos,hi,straight):
        m=self.m
        for j,b in enumerate(m.blocks_1):
            h=self.layer(h,b,(0,j),pos,hi,straight)
        for j,b in enumerate(m.blocks_2):
            s=self.layer(s,b,(1,j),pos,hi,straight)
        return m.head(m.ln_f(m.linear(torch.cat((h,s),dim=-1))))

    def verify(self,words):
        if self.pending is not None or len(words)!=self.n or not any(words):
            raise ValueError("No overlapping KV transaction allowed")
        count=list(map(len,words))
        if any(j+v>416 for j,v in zip(self.next,count)):
            raise ValueError("Position exceeds locked window")
        width=max(count)
        from io33 import EOS
        tok=torch.as_tensor([r+[EOS]*(width-n) for r,n in zip(words,count)],device=self.device)
        positions=[k if n else min(415,k) for k,n in zip(self.next,count)]
        starts=torch.tensor(positions,device=self.device)
        pos=starts[:,None]+torch.arange(width,device=self.device)[None,:]
        m=self.m
        h=m.tok_emb(tok)+m.pos_emb[0,(pos-1).clamp(max=414)]+m.type_emb(torch.ones_like(tok))
        straight=len(set(positions))==1
        # Use real query length for attention. Padded rows can never expose stale keys
        # to another row or to any actual query.
        hi=max(j+width for j in positions) if straight else max(j+max(1,n) for j,n in zip(positions,count))
        z=self.streams(h,h,pos,hi,straight)
        self.pending=count
        self.requests+=1
        self.row_tokens+=self.n*width
        return z

    def settle(self,consume):
        if self.pending is None or len(consume)!=self.n or any(not 0<=k<=m for k,m in zip(consume,self.pending)):
            raise ValueError("Invalid KV transaction commit length")
        self.next=[j+k for j,k in zip(self.next,consume)]
        self.pending=None
