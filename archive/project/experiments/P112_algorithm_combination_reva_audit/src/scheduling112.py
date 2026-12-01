"""B2's request scheduler with an independently checked slot-indexed PRA readout."""
import torch
from b2_prompt import ScopedScheduler, PromptCache
from kv_cache_compaction import SlotKV
from models92 import IncrementalState

class PointerSlots(PromptCache):
    def __init__(self, service):
        super().__init__(service)
        self.pra_state = None
        self.pra_keys = None

    def prefill(self, slots, prop, sym):
        SlotKV.prefill(self,slots,prop,sym)
        if self.pra_state is None:
            shape=(self.slots,1)
            self.pra_state=IncrementalState(torch.zeros(shape,device=prop.device,dtype=torch.long))
            self.pra_keys=prop.new_zeros((self.slots,20,self.base.structure.d))
        for field,data in vars(self.pra_state).items():
            data[slots]=(field=="ok")
        self.pra_keys[slots]=0.
        data=[(i,self.service.jobs[self.service.registry.owners[i]]) for i in slots]
        for j in range(max(len(r.spec["prompt"]) for _,r in data)):
            group=[(i,r.spec["prompt"]) for i,r in data if j<len(r.spec["prompt"])]
            ids=torch.tensor([[p[j-1] if j else self.service.bos] for _,p in group],device=prop.device)
            self.decode([i for i,_ in group],[j]*len(group),ids)
            self.prompt_row_tokens+=len(group)
        for _,r in data:
            for t in r.spec["prompt"]:
                assert t in self.service.masks.allowed_ids(r.prefix,415-r.position)
                r.prefix.append(self.service.g.itos[t])
                r.generated.append(t)
            assert r.prefix.phase=="second" and r.prefix.coverage_bits==0

    def decode(self, slots, positions, tokens):
        selected=torch.as_tensor(slots,device=tokens.device)
        meta=IncrementalState(tokens)
        for name,state in vars(self.pra_state).items():
            setattr(meta,name,state.index_select(0,selected))
        info=meta.append(tokens,self.base)
        past={"keys":self.pra_keys.index_select(0,selected)}
        hidden=[]
        hook=self.base.ln_f.register_forward_hook(lambda _,args,out: hidden.append(out))
        try:
            z=SlotKV.decode(self,slots,positions,tokens)
        finally:
            hook.remove()
        assert len(hidden)==1
        logits=self.base.structure.append(hidden[0],z,info,past,self.base.node_ids)
        for name,state in vars(self.pra_state).items():
            state.index_copy_(0,selected,getattr(meta,name))
        self.pra_keys.index_copy_(0,selected,past["keys"])
        return logits

class Scheduler112(ScopedScheduler):
    def __init__(self,model,grammar,cfg,device="cpu",trace=False):
        super().__init__(model,grammar,cfg,device,trace=trace)
        if getattr(model,"enabled",False):
            assert model.method=="PRA"
            self.cache=PointerSlots(self)
