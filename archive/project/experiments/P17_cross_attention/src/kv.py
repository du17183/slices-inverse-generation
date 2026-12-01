"""An evaluation-only causal cache. Adoption requires reference replay parity."""
import torch
from torch.nn import functional as F


class KVDecoder:
    def __init__(self, network):
        self.net=network
        self.base=getattr(network,"base",network)
        self.index=0
        self.storage={}
        self.trace=[]
        self.lengths=[]

    def get_block_size(self):
        return self.base.get_block_size()

    def step_block(self,h,layer,stream,index,pos):
        a=layer.attn
        if not hasattr(a,"key"):
            raise TypeError("Only the frozen explicit Q/K/V block is supported")
        b,_,d=h.shape
        z=layer.ln1(h)
        def split(x):
            return x.reshape(b,1,a.n_head,d//a.n_head).transpose(1,2)
        q=split(a.query(z))
        k=split(a.key(z))
        v=split(a.value(z))
        identity=(stream,index)
        if identity not in self.storage:
            shape=(b,a.n_head,self.get_block_size()+1,d//a.n_head)
            self.storage[identity]=(k.new_empty(shape),v.new_empty(shape))
        kbuf,vbuf=self.storage[identity]
        kbuf[:,:,pos:pos+1].copy_(k)
        vbuf[:,:,pos:pos+1].copy_(v)
        z=F.scaled_dot_product_attention(q,kbuf[:,:,:pos+1],vbuf[:,:,:pos+1],is_causal=False,dropout_p=0.)
        h=h+a.proj(z.transpose(1,2).reshape_as(h))
        return h+layer.mlp(layer.ln2(h))

    def streams(self,h,s,position):
        for i,layer in enumerate(self.base.blocks_1,start=1):
            h=self.step_block(h,layer,0,i,position)
            if self.extension and str(i) in self.net.modules_by_site:
                h=self.net.modules_by_site[str(i)](h,self.memory,self.mask)
        for i,layer in enumerate(self.base.blocks_2,start=1):
            s=self.step_block(s,layer,1,i,position)
        return self.base.head(self.base.ln_f(self.base.linear(torch.cat((h,s),-1))))

    def __call__(self,tokens,prop,sym):
        if self.base.training or tokens.shape[1]!=self.index+1:
            raise ValueError("Cache must consume an increasing causal eval prefix exactly once")
        if self.index==0:
            self.extension=hasattr(self.net,"modules_by_site")
            if self.extension:
                prop,self.memory,self.mask=self.net.memory(prop,None)
            types=tokens.new_zeros((len(tokens),1))
            p=self.base.prop_nn(prop.unsqueeze(1))+self.base.type_emb(types)
            s=self.base.sym_nn(sym).unsqueeze(1)+self.base.type_emb(types+2)
            self.streams(p,s,0)
        current=tokens[:,-1:]
        word=self.base.tok_emb(current)+self.base.pos_emb[:,self.index:self.index+1]+self.base.type_emb(torch.ones_like(current))
        self.index+=1
        return (self.streams(word,word,self.index),None,None,None)
