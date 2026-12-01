"""Verify the frozen base, initialization, mask, and active causal path on CPU."""
import os
import torch
from core import (HERE, PLAN, build, dump, read, train_statistics, vocab_for)

assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
torch.set_num_threads(1)
statistics=read(HERE/"configs/normalization_train_only.json")
assert statistics==train_statistics()
torch.manual_seed(42)
prop=torch.tensor([[-1.0,2.0],[-0.5,1.0]])
sym=torch.eye(7)[:2]
x=torch.randint(183,(2,12))
mutated=x.clone()
mutated[:,7:]=(mutated[:,7:]+1)%183
output={}
for arm in ("M2","M3","M4"):
    m,provenance=build("joint",42,arm,statistics)
    m.eval()
    with torch.no_grad():
        off=m(x,prop=prop,sym=sym,enabled=False)[0]
        initial=m(x,prop=prop,sym=sym,inspect=True)[0]
        assert torch.equal(off,initial), (arm,(off-initial).abs().max())
        for module in m.modules_by_site.values():
            module.output.weight.normal_(std=.002)
        first=m(x,prop=prop,sym=sym,inspect=True)
        second=m(mutated,prop=prop,sym=sym,inspect=True)
        differences=[(a[:,:7]-b[:,:7]).abs().max().item() for a,b in ((first[0],second[0]),(first[3],second[3]))]
        assert max(differences)<=1e-5, differences
        assert not torch.equal(first[0][:,7:],second[0][:,7:])
        missing=torch.tensor([[False,True],[True,True]])
        blocked=prop.masked_fill(missing,float("nan"))
        masked_a=m(x,prop=prop,sym=sym,missing=missing,inspect=True)
        masked_b=m(x,prop=blocked,sym=sym,missing=missing,inspect=True)
        assert torch.equal(masked_a[0],masked_b[0]) and torch.isfinite(masked_b[0]).all()
        if arm!="M4":
            for site in masked_a[2].values():
                assert site["attention"].shape==(2,8,13,3)
                assert site["attention"][0,:,:,1:].abs().max()==0
                assert site["attention"][1,:,:,:-1].abs().max()==0
                if arm=="M3":
                    g=site["gate"]
                    assert g.shape==(2,13,512) and 0<g.min()<=g.max()<1
        factor_a=prop.clone()
        factor_a[:,0]+=1.0
        factor_b=prop.clone()
        factor_b[:,1]+=1.0
        changed_a=(m(x,prop=factor_a,sym=sym)[0]-first[0]).abs().max().item()
        changed_b=(m(x,prop=factor_b,sym=sym)[0]-first[0]).abs().max().item()
        assert changed_a>0 and changed_b>0
    for p in m.base.parameters():
        p.requires_grad_(False)
    loss=m(x,targets=x,prop=prop,sym=sym)[1]
    named=list((name,p) for name,p in m.named_parameters() if p.requires_grad)
    grads=torch.autograd.grad(loss,[p for _,p in named])
    assert all(torch.isfinite(g).all() for g in grads)
    required=("memory.values","modules_by_site.3.output.weight")+(
        ("modules_by_site.3.gate.weight",) if arm=="M3" else ())
    measured={k:g.norm().item() for (k,_),g in zip(named,grads) if k in required}
    assert len(measured)==len(required) and min(measured.values())>0
    output[arm]=dict(initial_exact=True,strict_base_sha=provenance["weight_sha256"],causality_logit_hidden=differences,
                     property_perturbation=[changed_a,changed_b],masked_value_exact=True,gradients=measured,
                     additional_params=sum(p.numel() for _,p in named))
    del loss,m,grads
assert output["M4"]["additional_params"]==output["M3"]["additional_params"]
for task in ("eform","bandgap"):
    m,_=build(task,42,"M2",statistics)
    m.eval()
    with torch.no_grad():
        result=m(x,prop=prop[:,:1],sym=sym,inspect=True)
        assert result[0].shape==(2,12,183)
        assert torch.equal(result[2]["3"]["attention"][...,0],torch.ones((2,8,13)))
    output[task]=dict(single_property=True,vocabulary=len(vocab_for(task,42)))
assert not torch.cuda.is_initialized()
dump(HERE/"data/cpu_contract.json",output)
print("PASS: strict frozen checkpoints, exact initialization, two masks, hidden/logit causality, gradient and parameter matching",flush=True)
