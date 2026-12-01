"""Apply matched, inference-only gate replacements with identical sampled requests."""
import torch
from common87 import ROOT,read,sha
from core86 import OUT
import generate86

class ConstantHeadGate(torch.nn.Module):
    def __init__(self,gate):
        super().__init__()
        self.register_buffer("gate",gate)
    def forward(self,x):
        return self.gate.to(dtype=x.dtype).expand(*x.shape[:-1],-1)

def run(phase):
    if phase.startswith("ada_train:"):
        from ada_ablation87 import train
        from core86 import SEED
        train(SEED,phase.split(":",1)[1])
        return
    original=generate86.model_for
    def intercepted(c,disable=False):
        m=original(c,disable)
        if c.get("static_gate"):
            path=OUT/"manifests/gate_intervention_calibration.json"
            assert sha(path)==c["static_gate_sha"]
            magnitudes=read(path)
            assert magnitudes["checkpoint"]==c["sha256"]
            expected=set(magnitudes["means"])
            changed=set()
            for name,module in tuple(m.named_modules()):
                if name in expected:
                    parent,key=name.rsplit(".",1)
                    layer=m.get_submodule(parent)
                    value=torch.tensor(magnitudes["means"][name],dtype=torch.float32,device=next(m.parameters()).device)
                    assert value.shape==(module.out_features,) and torch.isfinite(value).all() and (value>=0).all()
                    setattr(layer,key,ConstantHeadGate(value))
                    changed.add(name)
            assert changed==expected
        return m
    generate86.model_for=intercepted
    generate86.run(phase)
