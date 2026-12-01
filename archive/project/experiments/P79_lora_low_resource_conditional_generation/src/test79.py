"""Check the real CPU model before taking a GPU lease."""
import torch
from constraints import Grammar
from data45 import START, START_SHA, STOI, batch
from mtp45 import loss
from common79 import OUT, dump, load_training, sha
from lora79 import adapter_count, make, load_parameters, merge, parameter_manifest, saved_parameters
from train79 import weights_digest

torch.set_num_threads(1)
data,_=load_training("D25")
xs=sorted(data,key=lambda row:len(row["ids"]))[:2]
x,y,_,p,s,flip=batch(xs)
a=make("A4")
b=make("A2")
checks={}
assert sha(START)==START_SHA and len(STOI)==183 and len(Grammar(STOI).stoi)==183
checks["native_tokenizer"]=True
params=parameter_manifest(a)
assert adapter_count(a)==96
assert all(torch.count_nonzero(w)==0 for n,w in a.named_parameters() if n.endswith(".b"))
checks["zero_initialization"]=True
with torch.no_grad():
    a.eval()
    b.eval()
    native=b(x,p,s)
    initial=a(x,p,s)
    torch.testing.assert_close(native,initial,rtol=0,atol=0)
    assert not torch.equal(a(x,p+1,s),initial)
checks["initial_eval_exact"]=True
checks["condition_input_effective"]=True
a.train()
prior=weights_digest(a)
optimizer=torch.optim.SGD([w for w in a.parameters() if w.requires_grad],lr=.01)
v,parts=loss(a,x,y,p,s,flip)
assert len(parts)==2 and torch.isfinite(v)
checks["native_K2_auxiliary_objective"]=True
v.backward()
assert all(w.grad is None for w in a.base.parameters() if not w.requires_grad)
assert any(w.grad.abs().max()>0 for n,w in a.named_parameters() if n.endswith(".b"))
assert any(w.grad.abs().max()>0 for w in a.extra.parameters() if w.grad is not None)
checks["adapter_and_auxiliary_gradients"]=True
optimizer.step()
assert prior==weights_digest(a)
checks["frozen_native_identity_after_update"]=True
checkpoint=OUT/"runtime/cpu_roundtrip.pt"
torch.save(dict(model=saved_parameters(a,"A4"),rng=torch.get_rng_state()),checkpoint)
z=torch.load(checkpoint,weights_only=True)
b=make("A4")
load_parameters(b,"A4",z["model"])
b.eval()
a.eval()
with torch.no_grad():
    expected=a(x,p,s)
    torch.testing.assert_close(b(x,p,s),expected,rtol=0,atol=0)
    checks["checkpoint_roundtrip_exact"]=True
    merge(b)
    err=float((expected-b(x,p,s)).abs().max())
    torch.testing.assert_close(b(x,p,s),expected,rtol=1e-5,atol=1e-4)
    checks["merged_eval"]=dict(max_abs=err)
dump(OUT/"runtime/cpu_contract.json",checks)
print(checks)
