"""Exact causal inference formula using the original MatterGPT modules and prior K/V.

Sliding past the learned position horizon rebuilds exactly the native cropped window.
No weights or module training state are changed.
"""
import torch
from torch.nn.functional import scaled_dot_product_attention


class CausalCache:
    def __init__(self,model,prop,sym):
        assert not model.training and not model.uses_flash_attn
        self.model=model
        self.prop=prop
        self.sym=sym
        self.states=None
        self.previous_length=0

    def branch(self,blocks,x,states,reset):
        for i,block in enumerate(blocks):
            att=block.attn
            z=block.ln1(x)
            b,t,c=z.shape
            def head(a):
                return a(z).view(b,t,att.n_head,c//att.n_head).transpose(1,2)
            q,k,v=head(att.query),head(att.key),head(att.value)
            if not reset:
                prev_k,prev_v=states[i]
                k=torch.cat((prev_k,k),dim=2)
                v=torch.cat((prev_v,v),dim=2)
            states[i]=(k,v)
            hidden=scaled_dot_product_attention(q,k,v,is_causal=reset,dropout_p=0.0)
            x=x+att.resid_drop(att.proj(hidden.transpose(1,2).contiguous().view(b,t,c)))
            x=x+block.mlp(block.ln2(x))
        return x

    def __call__(self,x):
        m=self.model
        full=x.shape[1]
        crop=full>m.block_size
        reset=self.states is None or crop or full!=self.previous_length+1
        p=(x[:,-m.block_size:] if crop else x) if reset else x[:,-1:]
        n=p.shape[1]
        pos=m.pos_emb[:,:n] if reset else m.pos_emb[:,full-1:full]
        z=m.drop(m.tok_emb(p)+pos+m.type_emb.weight[1])
        if reset:
            prop=m.prop_nn(self.prop[:,None,:])+m.type_emb.weight[0]
            sym=m.sym_nn(self.sym)[:,None,:]+m.type_emb.weight[2]
            x1,x2=torch.cat((prop,z),dim=1),torch.cat((sym,z),dim=1)
            self.states=([None]*len(m.blocks_1),[None]*len(m.blocks_2))
        else:
            x1=x2=z
        a=self.branch(m.blocks_1,x1,self.states[0],reset)
        b=self.branch(m.blocks_2,x2,self.states[1],reset)
        self.previous_length=full
        return m.head(m.ln_f(m.linear(torch.cat((a[:,-1],b[:,-1]),dim=-1))))
