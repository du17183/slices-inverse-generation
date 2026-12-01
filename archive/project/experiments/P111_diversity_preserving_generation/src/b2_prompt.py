"""Thin B2 input-policy adapter. Scheduling, cache ownership and transitions stay upstream."""
import types
from types import SimpleNamespace
import torch
from inference.scheduler_interface import Scheduler
from kv_cache_compaction import SlotKV
from benchmark import p16
from mask30 import Masks,Prefix

class PromptCache(SlotKV):
    def __init__(self,service):
        super().__init__(service.model,len(service.registry.owners))
        self.service=service
        self.prompt_row_tokens=0
    def prefill(self,slots,prop,sym):
        super().prefill(slots,prop,sym)
        pairs=[(i,self.service.jobs[self.service.registry.owners[i]]) for i in slots]
        data=[(i,r,list(r.spec.get("prompt",[]))) for i,r in pairs]
        n=max(len(p) for _,_,p in data)
        for j in range(n):
            here=[(i,p) for i,_,p in data if j<len(p)]
            t=torch.tensor([[p[j-1] if j else self.service.bos] for _,p in here],device=prop.device)
            super().decode([i for i,_ in here],[j]*len(here),t)
            self.prompt_row_tokens+=len(here)
        for _,r,p in data:
            mask=self.service.masks
            for t in p:
                if t not in mask.allowed_ids(r.prefix,415-r.position):
                    raise ValueError("Prompt token not allowed by frozen C2")
                r.prefix.append(self.service.g.itos[t])
                r.generated.append(t)
            if p and (r.prefix.phase!="second" or r.prefix.coverage_bits!=0):
                raise ValueError("Prompt has invalid current parser state")

class ScopedScheduler(Scheduler):
    def __init__(self,model,g,config,device="cpu",*,policy="default",trace=False):
        super().__init__(model,g,config,device,trace=trace)
        if config.scheduler!="B2":raise ValueError("P111 uses B2, standalone P108 B0 remains available")
        self.cache=PromptCache(self)
        code=Scheduler._step
        space=dict(code.__globals__)
        if policy=="greedy":
            space["draw"]=lambda probabilities,uniforms:probabilities.argmax(-1)
            space["p16"]=SimpleNamespace(p15=SimpleNamespace(filtered=lambda z,k,p:z))
        elif policy in ("temperature","nucleus"):
            if policy=="temperature":
                filter_=lambda z,k,p:p16.p15.filtered(z*.9/1.05,k,p)
            else:
                filter_=lambda z,k,p:p16.p15.filtered(z,k,.8)
            space["p16"]=SimpleNamespace(p15=SimpleNamespace(filtered=filter_))
        elif policy!="default":
            raise ValueError(policy)
        self._step=types.MethodType(types.FunctionType(code.__code__,space,code.__name__),self)
