"""Engine checks on the actual frozen model, independently on CPU and GPU."""
from pathlib import Path
import torch
from torch.nn import functional as F

from architecture86 import build,cache_for,extra_names,aux_metrics,training_stage
from core86 import OUT,METHODS,dump
from data45 import STOI,EOS

def data(device):
    rng=torch.Generator().manual_seed(850177)
    x=torch.randint(0,len(STOI),(2,21),generator=rng).to(device)
    p=torch.tensor([[-1.2],[-.8]],device=device)
    s=torch.eye(7,device=device)[[0,4]]
    y=torch.randint(0,len(STOI),x.shape,generator=rng).to(device)
    return x,y,p,s

@torch.inference_mode()
def differences(base,x,p,s):
    cache=cache_for(base)
    a=base(x,prop=p,sym=s)[0]
    z=torch.cat([cache(x[:,:k],p,s)[0] for k in range(1,x.shape[1]+1)],dim=1)
    size=sum(x.numel()*x.element_size() for kv in cache.storage.values() for x in kv)
    size+=sum(v.numel()*v.element_size() for s in getattr(cache,"locals",{}).values() for v in s.values())
    return float((a-z).abs().max()),size

def check(method,device,artifact):
    ref=build("MLE").eval().to(device)
    m=build(method).eval().to(device)
    identity=ref.base.state_dict()
    state=m.base.state_dict()
    assert all(torch.equal(value,state[name]) for name,value in identity.items())
    x,y,p,s=data(device)
    with torch.no_grad():
        native=ref.base(x,prop=p,sym=s)[0]
        value=m.base(x,prop=p,sym=s)[0]
        diff=float((value-native).abs().max())
        assert diff<=5e-5,diff
        alt=x.clone()
        alt[:,13:]=(alt[:,13:]+17)%len(STOI)
        causal=float((m.base(alt,prop=p,sym=s)[0][:,:13]-value[:,:13]).abs().max())
        assert causal<=5e-5,causal
        before=float((m.base(x[:,:13],prop=p,sym=s)[0]-value[:,:13]).abs().max())
        padded=alt.clone()
        padded[:,13:]=EOS
        after=float((m.base(padded,prop=p,sym=s)[0][:,:13]-value[:,:13]).abs().max())
        assert max(before,after)<=5e-5,(before,after)
        target_diff=float((m.base(x,targets=y,prop=p,sym=s)[0]-m.base(x,targets=(y+1)%len(STOI),prop=p,sym=s)[0]).abs().max())
        assert target_diff==0.
        init_kv,size=differences(m.base,x,p,s)
        assert init_kv<=1e-4,init_kv
    m.train()
    masked=y.clone()
    masked[0,-4:]=-100
    training_stage(m,100,100) if method.endswith("Forward") else training_stage(m,1,100)
    objective,_,_=aux_metrics(m,x,masked,p,s,torch.zeros_like(y,dtype=torch.bool))
    objective.backward()
    names=set(extra_names(m))
    gradients={}
    for k,v in m.named_parameters():
        if k in names:
            if v.grad is None:
                continue
            assert torch.isfinite(v.grad).all(),k
            norm=float(v.grad.norm())
            if norm==0.:
                continue
            gradients[k]=norm
            with torch.no_grad():
                v.add_(v.grad/norm,alpha=-.01)
    if names:
        assert gradients, "No active new parameter gradient"
    m.eval()
    with torch.no_grad():
        drift=float((m.base(x,prop=p,sym=s)[0]-value).abs().max())
        if getattr(m.base,"method",None):
            assert drift>1e-6
    final_kv,size=differences(m.base,x,p,s)
    assert final_kv<=1e-4,final_kv
    if artifact:
        torch.save(m.state_dict(),artifact)
        rebuilt=build(method).eval().to(device)
        rebuilt.load_state_dict(torch.load(artifact,map_location="cpu",weights_only=True),strict=True)
        v=m.base(x,prop=p,sym=s)[0]
        with torch.no_grad():
            assert torch.equal(v,rebuilt.base(x,prop=p,sym=s)[0])
        artifact.unlink()
    return dict(method=method,device=device,step0_fp32_max_abs=diff,causal_max_abs=causal,
                prefix_no_padding_max_abs=before,right_padding_max_abs=after,targets_change_max_abs=target_diff,
                step0_kv_max_abs=init_kv,nonzero_adapters_kv_max_abs=final_kv,kv_and_canon_capacity_bytes_batch2=size,
                adapter_gradient_norms=gradients,adapter_names=sorted(names),without_base_update_drift=drift,
                saved_strict_reload=bool(artifact),old_parameters_identical=True,status="PASS")

def run():
    torch.set_num_threads(1)
    import traceback
    import sys
    for m in (sys.argv[1:] or METHODS):
        try:
            d=check(m,"cpu",OUT/"runtime"/f"{m}_smoke_temporary.pt")
        except Exception as e:
            d=dict(status="ENGINEERING BLOCKED",error=str(e),trace=traceback.format_exc())
        dump(OUT/"manifests"/f"cpu_check_{m}.json",d)
        print(m,d["status"],flush=True)

if __name__=="__main__":
    run()
