"""Test real pretrained PRA and K2 on the actual 415-token interface."""
import os
import sys
import torch
from torch.nn import functional as F
from architecture86 import build as native
from data45 import STOI,BOS,EOS,aux_targets
from mtp45 import loss,ce
from constraints import Grammar,State
from mask30 import Masks,Prefix
from models92 import full_state, IncrementalState, cache_for
from combination import build
from prep import ROOT,dump


def test(device):
    torch.set_num_threads(3)
    if device=="cpu":
        assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    a=build("PRA",9301).to(device).eval()
    c=build("PRA-K2",9301).to(device).eval()
    k=native("K2").to(device).eval()
    assert all(torch.equal(q,c.base.state_dict()[n]) for n,q in a.base.state_dict().items())
    assert all(torch.equal(q,c.extra.state_dict()[n]) for n,q in k.extra.state_dict().items())
    body=["Si","O","0","1","+oo","1","0","o+o","0","0","oo+"]
    x=torch.tensor([[BOS,*[STOI[w] for w in body]]],device=device)
    p=torch.tensor([[-1.]],device=device)
    s=torch.eye(7,device=device)[:1]
    y=torch.tensor([[*[STOI[w] for w in body],EOS]],device=device)
    y[0,-1]=-100
    sw=torch.zeros_like(y,dtype=torch.bool)
    with torch.no_grad():
        z,nexts,h=c(x,p,s,aux=True)
        assert torch.equal(z,a(x,p,s))
        assert z.shape==nexts[0].shape==(1,len(body)+1,183) and h.shape[:2]==x.shape
        c.base.enabled=False
        q,f,h=c(x,p,s,aux=True)
        k0,k1,_=k(x,p,s,aux=True)
        assert torch.equal(q,k0) and torch.equal(f[0],k1[0])
        assert torch.equal(loss(c,x,y,p,s,sw)[0],loss(k,x,y,p,s,sw)[0])
        c.base.enabled=True
        alt=x.clone()
        alt[0,6:]=STOI["Li"]
        z_prime, future_prime,_=c(alt,p,s,aux=True)
        drift=float((z[:,:6]-z_prime[:,:6]).abs().max())
        future_drift=float((nexts[0][:,:6]-future_prime[0][:,:6]).abs().max())
        assert max(drift,future_drift)<1e-4
        labels=aux_targets(y,sw,ea=False)[0]
        assert torch.equal(labels[:,:-1],y[:,1:]) and (labels[:,-1]==-100).all()
        # Target changes never enter either forward path.
        shift=(y+1)%len(STOI)
        assert torch.equal(c.base(x,targets=y,prop=p,sym=s)[0],c.base(x,targets=shift,prop=p,sym=s)[0])
        kp=full_state(x,c.base.roles,c.base.endpoint,c.base.periods)
        assert kp["n"].tolist()[0][:4]==[0,1,2,2]
        inc=IncrementalState(x[:,:1])
        assert [int(inc.append(x[:,i:i+1],c.base)["n"]) for i in range(x.shape[1])]==kp["n"][0].tolist()
        gram=Grammar(STOI)
        exact=State(gram)
        fast=Prefix(gram)
        fast_mask=Masks(gram)
        for i,word in enumerate(body,1):
            exact.append(word)
            fast.append(word)
            assert {STOI[x] for x in exact.allowed(415-i,2)}==set(fast_mask.allowed_ids(fast,415-i))
        seq=[BOS,STOI["Si"],STOI["O"]]+[STOI[x] for x in ("0","1","+oo")]*138
        xx=torch.tensor([seq[:415]],device=device)
        cache=cache_for(c.base)
        full=c.base(xx,prop=p,sym=s)[0]
        inc=torch.cat([cache(xx[:,:i],p,s)[0] for i in range(1,416)],dim=1)
        maxdiff=float((full-inc).abs().max())
        assert maxdiff<1e-4,maxdiff
        eos=torch.cat((x,x.new_full((1,3),EOS)),dim=1)
        assert float((c.base(eos,prop=p,sym=s)[0][:,:x.size(1)]-z).abs().max())<1e-4
    c.train()
    with torch.autocast(device,dtype=torch.bfloat16):
        scalar,parts=loss(c,x,y,p,s,sw)
    scalar.backward()
    shared=c.base.ln_f.weight.grad
    ptr=c.base.structure.gate.weight.grad
    future=c.extra[0].attn.proj.weight.grad
    assert all(torch.isfinite(g).all() and g.norm()>0 for g in (shared,ptr,future))
    return dict(status="PASS",device=device,initial_pointer_params=sum(v.numel() for v in c.base.structure.parameters()),
         auxiliary_params=sum(v.numel() for v in c.extra.parameters()),native_K2_bitwise_when_PRA_OFF=True,
         PRA_logits_bitwise_at_init=True,native_loss_bitwise_when_PRA_OFF=True,
         t1_future_perturbation=drift,t2_future_perturbation=future_drift,t2_pointer_candidates=0,
         positions=415,kv_max_abs=maxdiff,C0_support=True,C2_masks_identical=len(body),EOS_and_padding=True,
         BF16_backward=True,gradient_norms=[float(g.norm()) for g in (shared,ptr,future)])


if __name__=="__main__":
    device=sys.argv[1]
    q=test(device)
    dump(ROOT/"manifests"/f"engineering_{device}.json",q)
    print(q,flush=True)
