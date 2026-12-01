"""Reproduce the profiler entrypoint's autograd lifetime issue on tiny CPU tensors."""
import ast
import os
from common107 import *

def main():
    import torch
    from kv_cache_compaction import SlotKV
    from cpu_tests import tiny

    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    src=HERE/"src/benchmark.py"
    with src.open() as f:
        tree=ast.parse(f.read())
    functions={node.name: node for node in tree.body if isinstance(node,ast.FunctionDef)}
    def deco(name):return [ast.unparse(x) for x in functions[name].decorator_list]
    evidence={}
    for mode in ("default_grad_mode","explicit_inference_mode"):
        ctx=torch.enable_grad() if mode=="default_grad_mode" else torch.inference_mode()
        with ctx:
            model=tiny()
            c=SlotKV(model,2)
            c.prefill([0,1],torch.tensor([[-1.],[-.5]]),torch.eye(7)[:2])
            for step in range(2):
                c.decode([0,1],[step,step],torch.tensor([[5],[7]]))
            flags=[dict(requires_grad=bool(x.requires_grad),grad_fn=type(x.grad_fn).__name__ if x.grad_fn else None)
                   for tensors in c.storage.values() for x in tensors]
        evidence[mode]=flags
    assert all(x["requires_grad"] for x in evidence["default_grad_mode"])
    assert not any(x["requires_grad"] for x in evidence["explicit_inference_mode"])
    save(LOG/"kernel_probe_oom_cpu_diagnosis.json",dict(run_wrapper_decorators=deco("run"),phase_decorators=deco("run_phase"),
        cpu_buffers=evidence,diagnosis="The standalone probe called run_phase outside torch.inference_mode; cache tensors tracked autograd. No backward or optimizer.",
        scope="CPU reproduction confirms graph retention path, not the exact GPU memory allocation breakdown. GPU probe not rerun."))

if __name__=="__main__":
    main()

