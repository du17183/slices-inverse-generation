"""Minimal checks on P80's actual shared auxiliary and P79-compatible LoRA."""
import torch
from common80 import GROUPS,OUT,dump,training
import lora79
import train80
from data45 import batch
from mtp45 import loss
from train79 import weights_digest

torch.set_num_threads(1)
results={}
for s in GROUPS:
    arm1,arm2=f"{s}1",f"{s}2"
    rows,tape=training(arm1)
    rows2,tape2=training(arm2)
    assert rows==rows2 and (tape==tape2).all()
    selected=sorted(rows,key=lambda r:len(r["ids"]))[:2]
    x,y,_,p,sy,swap=batch(selected)
    full=train80.make(arm1).eval()
    peft=train80.make(arm2).eval()
    assert lora79.adapter_count(peft)==96
    assert all(torch.count_nonzero(v)==0 for n,v in peft.named_parameters() if n.endswith(".b"))
    assert all(torch.equal(v,peft.extra.state_dict()[k]) for k,v in full.extra.state_dict().items())
    with torch.no_grad():
        torch.testing.assert_close(full(x,p,sy),peft(x,p,sy),rtol=0,atol=0)
    original=weights_digest(peft)
    peft.train()
    opt=torch.optim.SGD([v for v in peft.parameters() if v.requires_grad],lr=.01)
    total,parts=loss(peft,x,y,p,sy,swap)
    total.backward()
    assert len(parts)==2 and torch.isfinite(total)
    assert any(v.grad is not None and v.grad.abs().max()>0 for v in peft.extra.parameters())
    assert any(v.grad is not None and v.grad.abs().max()>0 for n,v in peft.named_parameters() if n.endswith(".b"))
    opt.step()
    assert weights_digest(peft)==original
    pth=OUT/"runtime"/f"cpu_group_{s}.pt"
    torch.save(lora79.saved_parameters(peft,"A4"),pth)
    saved=torch.load(pth,map_location="cpu",weights_only=True)
    test=train80.make(arm2).eval()
    lora79.load_parameters(test,"A4",saved)
    peft.eval()
    with torch.no_grad():
        pred=peft(x,p,sy)
        torch.testing.assert_close(test(x,p,sy),pred,rtol=0,atol=0)
        lora79.merge(test)
        merged=test(x,p,sy)
        torch.testing.assert_close(merged,pred,rtol=1e-5,atol=1e-4)
    results[f"S{s}"]=dict(pass_=True,groups_equal=True,start_exact=True,initial_auxiliary_exact=True,
                          frozen_exact_after_update=True,native_auxiliary_gradient=True,adapter_gradient=True,
                          reload_exact=True,merge_delta=float((merged-pred).abs().max()))
    print(s,results[f"S{s}"],flush=True)
dump(OUT/"manifests/cpu_contract.json",results)
