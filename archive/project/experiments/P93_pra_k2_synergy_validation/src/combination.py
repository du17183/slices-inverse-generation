"""Reuse both frozen components with a causally aligned hidden-state hook."""
import torch
from arch46 import Replica
from architecture86 import build as native
import models92

ARMS = ("MLE", "K2", "PRA", "PRA-K2")


class Combined(Replica):
    def __init__(self, seed):
        super().__init__("M3",42)
        self.base=models92.build("PRA",seed).base

    def forward(self,x,p,s,aux=False,return_hidden=False):
        if not aux and not return_hidden:
            return self.base(x,prop=p,sym=s)[0]
        captured=[]
        def fused(module,args,out):
            captured.append(out[:,1:])
        hook=self.base.ln_f.register_forward_hook(fused)
        try:
            main=self.base(x,prop=p,sym=s)[0]
        finally:
            hook.remove()
        if len(captured)!=1 or captured[0].shape[:2]!=x.shape:
            raise RuntimeError("Fused h_t must have exactly one entry per observed token")
        hidden=captured[0]
        return main, tuple(self.base.head(block(hidden)[0]) for block in self.extra) if aux else (),hidden


def build(arm,seed):
    if arm=="PRA-K2":
        return Combined(seed)
    if arm=="PRA":
        return models92.build("PRA",seed)
    return native(arm)
