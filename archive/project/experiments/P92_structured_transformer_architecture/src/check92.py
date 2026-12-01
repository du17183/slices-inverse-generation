"""Compare prefix and cache with the actual tokenizer, pretrained model and C2 parser."""
from importlib import import_module
from pathlib import Path
import os
import sys
import traceback

import torch

import core82
from architecture86 import build as old
from constraints import Grammar, State
from core86 import dump, sha
from data45 import BOS, EOS, STOI
from mask30 import Masks, Prefix
from model import MatterGPTConfig
from models92 import Structured, METHODS, build, cache_for, full_state, IncrementalState

ROOT = Path(__file__).resolve().parents[1]


def comparison(model, inputs):
    x,p,s = inputs
    with torch.inference_mode():
        full = model(x,prop=p,sym=s)[0]
        cache = cache_for(model)
        out = torch.cat([cache(x[:,:i],p,s)[0] for i in range(1,x.size(1)+1)],dim=1)
        return float((full-out).abs().max())


def parser(net,rows,device):
    g=Grammar(STOI)
    total,mask_checks=0,0
    parity={"atoms":0,"edge":0,"second":1,"image":2}
    for row in rows:
        ids=row["ids"]
        tokens=torch.tensor([ids],device=device)
        st = full_state(tokens,net.roles,net.endpoint,net.periods)
        inc=IncrementalState(tokens[:,:1])
        independent=State(g)
        fast=Prefix(g)
        masks=Masks(g)
        for i,w in enumerate(ids):
            q=inc.append(tokens[:,i:i+1],net)
            for key in ("n","phase","edge","good","count","axes"):
                assert bool(torch.equal(q[key],st[key][:,i:i+1])), (i,key)
            if i:
                independent.append(g.itos[w])
                fast.append(g.itos[w])
            if independent.phase in parity:
                assert int(q["phase"].item())==parity[independent.phase]
                assert q["n"].item()==independent.n and q["good"].item()
            if i > 0 and i < len(ids)-1:
                if isinstance(fast.phase, str):
                    allow=masks.allowed_ids(fast,415-i)
                    native=independent.allowed(415-i,2)
                    assert set(allow)=={STOI[token] for token in native}, (i,independent.phase)
                    mask_checks+=1
            total+=1
    return dict(parser_positions=total,c2_positions=mask_checks)


def check(method, device):
    ref = old("MLE").eval().to(device)
    net = build(method).eval().to(device)
    base = net.base
    prior=ref.base.state_dict()
    present=base.state_dict()
    assert all(torch.equal(t,present[k]) for k,t in prior.items())
    # Similar length pairs allow EOS/padding and independently batched cache alignment.
    data=core82.rows(20000)
    sample=sorted(data,key=lambda row:len(row["ids"]))
    rows=[sample[24],sample[56]]
    ids=[it["ids"] for it in rows]
    length=max(map(len,ids))
    x=torch.tensor([a+[EOS]*(length-len(a)) for a in ids],device=device)
    p=torch.tensor([[-1.],[-.8]],device=device)
    s=torch.eye(7,device=device)[:2]
    y=torch.roll(x,-1,1)
    y[:,-1]=-100
    anchor=12
    other=x.clone()
    other[:,anchor:]=STOI["Si"]
    with torch.no_grad():
        native=ref.base(x,prop=p,sym=s)[0]
        base.enabled=False
        off=base(x,prop=p,sym=s)[0]
        base.enabled=True
        initial=base(x,prop=p,sym=s)[0]
        identity=float((off-native).abs().max())
        assert identity==0
        init_prob=float((initial.float().softmax(-1)-native.float().softmax(-1)).abs().max())
        assert init_prob<5e-5
    initial_cache=comparison(base,(x,p,s))
    assert initial_cache<=1e-4,initial_cache
    net.train()
    opt=torch.optim.AdamW(net.parameters(),lr=1e-4)
    for i in range(2):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device,dtype=torch.bfloat16):
            z=base(x,prop=p,sym=s)[0]
            loss=torch.nn.functional.cross_entropy(z.float().transpose(1,2),y,ignore_index=-100)
        assert torch.isfinite(loss)
        loss.backward()
        norms = {k: float(v.grad.float().norm()) for k,v in base.structure.named_parameters()
                 if v.grad is not None}
        assert any(v>0 for v in norms.values()) and all(torch.isfinite(torch.tensor(list(norms.values()))))
        opt.step()
    base.eval()
    with torch.inference_mode():
        causal=float((base(x,prop=p,sym=s)[0][:,:anchor]-base(other,prop=p,sym=s)[0][:,:anchor]).abs().max())
        trim=float((base(x,prop=p,sym=s)[0][:,:anchor]-base(x[:,:anchor],prop=p,sym=s)[0]).abs().max())
        assert max(causal,trim)<=1e-4,(causal,trim)
        assert torch.equal(base(x,targets=y,prop=p,sym=s)[0],base(x,targets=(y+7)%len(STOI),prop=p,sym=s)[0])
    trained_cache=comparison(base,(x,p,s))
    assert trained_cache<=1e-4,trained_cache
    par=parser(base,[sample[1000],sample[13000],sample[-1]],device)
    # Actual 415 position geometry, with a small two-layer Transformer for 415 incremental calls.
    tiny=MatterGPTConfig(len(STOI),415,n_layer=2,n_head=4,n_embd=64,num_props=1,use_flash_attn=False)
    long=Structured(tiny).to(device).eval()
    long.install(method)
    long.to(device)
    for v in long.structure.parameters():
        if not bool(v.detach().abs().max()):
            with torch.no_grad():
                v.normal_(std=.005)
    seq=[BOS,STOI["Si"],STOI["O"]] + [STOI[k] for k in ("0","1","+oo")] * 138
    wide=torch.tensor([seq[:415]],device=device)
    assert wide.size(1)==415
    drift=comparison(long,(wide,p[:1],s[:1]))
    assert drift<=1e-4,drift
    temp=ROOT/"runtime"/f"{method}_{device}_roundtrip.pt"
    torch.save(net.state_dict(),temp)
    final=build(method).eval().to(device)
    final.load_state_dict(torch.load(temp,weights_only=True,map_location=device),strict=True)
    with torch.inference_mode():
        assert torch.equal(final.base(x,prop=p,sym=s)[0],base(x,prop=p,sym=s)[0])
    return dict(status="PASS",device=device,original_weights_exact=True,disabled_logits_exact=True,
          full_parameters=sum(v.numel() for v in base.parameters()),new_parameters=sum(v.numel() for v in base.structure.parameters()),
          step0_max_prob_diff=init_prob,initial_kv_max_abs=initial_cache,nonzero_kv_max_abs=trained_cache,
          compact_415_kv_max_abs=drift,causal_max_abs=causal,trimmed_prefix_difference=trim,mixed_precision_backward=True,
          gradients=norms,eos_padding_inputs=True,strict_roundtrip_sha256=sha(temp),**par)


if __name__ == "__main__":
    device = sys.argv[1]
    torch.set_num_threads(2)
    if device == "cpu":
        assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    arms = sys.argv[2:] or METHODS
    for m in arms:
        try:
            result=check(m,device)
        except Exception as err:
            result=dict(status="FAIL",error=str(err),trace=traceback.format_exc())
        dump(ROOT/"manifests"/f"{device}_{m}.json",result)
        print(m,result["status"],result.get("error",""),flush=True)
