"""Only CPU interface tests, including strict load of a frozen P14 base."""
import json
import os
import sys

import torch

from cross_attention import CrossAttentionAdapter
from freeze import P14, ROOT

sys.path.insert(0, str(P14/"repositories/SLICES-v4.0.2/MatterGPT/1_train_generate"))
from model import MatterGPT, MatterGPTConfig

torch.manual_seed(261122864)
torch.set_num_threads(1)
assert os.environ.get("CUDA_VISIBLE_DEVICES")==""


def unwrap(module, token, prop, sym):
    pure = module.base(token, prop=prop, sym=sym)[0]
    off = module(token, prop=prop, sym=sym, enabled=False)[0]
    native_logits = module.base.head(module.original_hidden(token, prop, sym)[0])[:, 1:]
    assert torch.equal(pure, off)
    assert torch.equal(pure, native_logits)
    return float((pure-off).abs().max())


toy = dict(n_layer=2, n_head=2, n_embd=16, num_props=2, sym_dim=7, vocab_size=23, block_size=24)
obj = CrossAttentionAdapter(MatterGPT(MatterGPTConfig(**toy)),16,2,2).eval()
x = torch.randint(23,(2,12))
prop = torch.tensor([[-1., 2.],[-.5,3.]])
sym = torch.eye(7)[:2]
pad = torch.tensor([[False,True],[True,False]])
mem, mask = obj.encoder(prop,sym,pad)
assert mem.shape == (2,3,16) and mask.shape == (2,3) and torch.equal(mask[:,:2],pad)
assert not mask[:,2].any()
hidden,_,_ = obj.original_hidden(x,prop,sym)
out, gate = obj.adapt(hidden,mem,mask)
assert out.shape == hidden.shape == (2,13,16) and gate.shape == (2,13,1)
assert torch.isfinite(gate).all() and (0 < gate).all() and (gate < 1).all()
changed = mem.clone()
changed[mask] = 200
out_changed,_ = obj.adapt(hidden,changed,mask)
assert torch.allclose(out,out_changed,atol=1e-6,rtol=1e-6)
loss = obj(x,targets=x,prop=prop,sym=sym,enabled=True,padding=pad)[1]
params = dict(obj.named_parameters())
needed = ("encoder.scalar.weight","encoder.symmetry.weight","attention.in_proj_weight","attention.out_proj.weight","gate.weight")
grad = torch.autograd.grad(loss,[params[k] for k in needed])
assert all(torch.isfinite(v).all() and v.abs().max()>0 for v in grad)
through_mask = torch.autograd.grad(obj.adapt(hidden.detach(),mem,mask)[0].sum(),mem)[0]
assert (through_mask[mask] == 0).all() and through_mask[~mask].abs().max()>0
mask_error = float((out-out_changed).abs().max())
toy_off = unwrap(obj,x,prop,sym)
variant=x.clone()
variant[:,7:]=(variant[:,7:]+1)%toy["vocab_size"]
a=obj(x,prop=prop,sym=sym,enabled=True)[0]
b=obj(variant,prop=prop,sym=sym,enabled=True)[0]
toy_prefix=float((a[:,:7]-b[:,:7]).abs().max())
assert toy_prefix<=1e-6 and not torch.equal(a[:,7:],b[:,7:])
cond_change = obj(x,prop=prop+1,sym=sym,enabled=True)[0]
assert (a-cond_change).abs().max()>0

folder=P14/"experiments/baseline_joint_seed42"
conf=json.loads((folder/"config.yaml").read_text())["params"]
net=MatterGPT(MatterGPTConfig(**conf))
net.load_state_dict(torch.load(folder/"baseline.pt",map_location="cpu",weights_only=True),strict=True)
adapter=CrossAttentionAdapter(net,conf["n_embd"],conf["n_head"],conf["num_props"]).eval()
with torch.inference_mode():
    real=torch.randint(conf["vocab_size"],(2,12))
    control=real.clone()
    control[:,7:]=(control[:,7:]+1)%conf["vocab_size"]
    real_off=unwrap(adapter,real,prop,sym)
    first=adapter(real,prop=prop,sym=sym,enabled=True)[0]
    second=adapter(control,prop=prop,sym=sym,enabled=True)[0]
    real_prefix=float((first[:,:7]-second[:,:7]).abs().max())
    assert real_prefix<=1e-5 and not torch.equal(first[:,7:],second[:,7:])
assert not torch.cuda.is_initialized()
result=dict(num_properties=2, memory_shape=list(mem.shape), query_shape=list(hidden.shape),
            padding_max_error=mask_error, toy_prefix_max_error=toy_prefix, real_prefix_max_error=real_prefix,
            toy_off_max_error=toy_off, real_off_max_error=real_off,
            gradients={name:float(g.abs().max()) for name,g in zip(needed,grad)}, gate_min=float(gate.detach().min()),
            gate_max=float(gate.detach().max()), baseline="baseline_joint_seed42", strict_load=True)
with (ROOT/"data/cross_attention_cpu.json").open("x") as stream:
    json.dump(result,stream,indent=2)
print(json.dumps(result,indent=2),flush=True)
