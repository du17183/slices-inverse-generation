"""Row-owned slabs across layers, with masked attention on variable-length prefixes."""
import torch
from torch.nn import functional as F

def compact_cache(cache, survivors):
    bytes_copied=0
    for key, layers in cache.storage.items():
        shrunk=[]
        for buf in layers:
            # Only the prefix through cache.index has been read/written so far.
            shape=(len(survivors),*buf.shape[1:])
            new=buf.new_empty(shape)
            prefix=buf[:,:,:cache.index+1].index_select(0,survivors)
            new[:,:,:cache.index+1].copy_(prefix)
            bytes_copied+=2*prefix.numel()*prefix.element_size()
            shrunk.append(new)
        cache.storage[key]=tuple(shrunk)
    return bytes_copied

class SlotKV:
    def __init__(self, base, slots):
        if base.training or hasattr(base,"modules_by_site"):
            raise ValueError("Explicit frozen MLE inference backbone required")
        self.base=base
        self.slots=slots
        self.storage={}
        self.highest_bytes=0
        self.copy_bytes=0

    @property
    def allocated_bytes(self):
        return sum(x.numel()*x.element_size() for layers in self.storage.values() for x in layers)

    def block(self, h, layer, branch, i, slot, pos, span, mask, dense, uniform):
        a=layer.attn
        b,_,d=h.shape
        z=layer.ln1(h)
        def split(x):
            return x.reshape(b,1,a.n_head,d//a.n_head).transpose(1,2)
        q,k,v=(split(f(z)) for f in (a.query,a.key,a.value))
        index=(branch,i)
        if index not in self.storage:
            shape=(self.slots,a.n_head,self.base.get_block_size()+1,d//a.n_head)
            # Masking unfilled entries after dot-product is insufficient with NaNs.
            self.storage[index]=(k.new_zeros(shape),v.new_zeros(shape))
            self.highest_bytes=self.allocated_bytes
        outs=[]
        for buf,value in zip(self.storage[index],(k,v),strict=True):
            if dense:
                buf[:b,:,span-1:span].copy_(value)
                out=buf[:b,:,:span]
            else:
                buf.transpose(1,2)[slot,pos]=value[:,:,0]
                out=buf[:,:,:span].index_select(0,slot)
                self.copy_bytes+=out.numel()*out.element_size()
            outs.append(out)
        result=F.scaled_dot_product_attention(q,*outs,attn_mask=None if uniform else mask,is_causal=False,dropout_p=0.)
        h=h+a.proj(result.transpose(1,2).reshape_as(h))
        return h+layer.mlp(layer.ln2(h))

    def forward(self, h, s, slots, positions):
        if len(set(slots))!=len(slots) or min(slots)<0 or max(slots)>=self.slots:
            raise ValueError("Invalid physical slots")
        span=max(positions)+1
        if span>self.base.get_block_size()+1:
            raise ValueError("Frozen cache horizon exceeded")
        uniform=positions[0]==span-1 and all(p==span-1 for p in positions)
        dense=uniform and list(slots)==list(range(len(slots)))
        slot=torch.as_tensor(slots,device=h.device)
        pos=torch.as_tensor(positions,device=h.device)
        mask=None if uniform else (torch.arange(span,device=h.device)[None,:]<=pos[:,None])[:,None,None,:]
        for stream,layers in enumerate((self.base.blocks_1,self.base.blocks_2)):
            state=h if stream==0 else s
            for i,layer in enumerate(layers,start=1):
                state=self.block(state,layer,stream,i,slot,pos,span,mask,dense,uniform)
            if stream==0:h=state
            else:s=state
        return self.base.head(self.base.ln_f(self.base.linear(torch.cat((h,s),-1))))

    def prefill(self, slots, prop, sym):
        types=torch.zeros((len(slots),1),dtype=torch.long,device=prop.device)
        p=self.base.prop_nn(prop.unsqueeze(1))+self.base.type_emb(types)
        s=self.base.sym_nn(sym).unsqueeze(1)+self.base.type_emb(types+2)
        self.forward(p,s,slots,[0]*len(slots))

    def decode(self, slots, positions, tokens):
        idx=torch.as_tensor(positions,device=tokens.device)
        word=self.base.tok_emb(tokens)+self.base.pos_emb[0,idx][:,None,:]+self.base.type_emb(torch.ones_like(tokens))
        return self.forward(word,word,slots,[p+1 for p in positions])

