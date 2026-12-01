"""Preserve upstream model/parameter names and explicitly project missing conditions."""
from collections.abc import Iterable
from contextlib import contextmanager
import os
import sys

import torch
from torch.nn import functional as F

from io27 import BOS,EOS,HERE,ROOT,P17,UP,VOCAB,WINDOW,STOI,SYSTEMS,digest,dump,read

sys.path.append(str(UP))
from dataset import SliceDataset
from model import MatterGPT, MatterGPTConfig

SETTINGS=dict(n_layer=8,n_head=8,n_embd=512,sym_dim=7,vocab_size=len(VOCAB),block_size=WINDOW,num_props=1)


def model():
    return MatterGPT(MatterGPTConfig(**SETTINGS))


def read_weight(path):
    return torch.load(path,map_location="cpu",weights_only=True)


def save_weight(path,m):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    temp=path.with_suffix(".partial")
    torch.save({name:t.detach().cpu() for name,t in m.state_dict().items()},temp)
    temp.rename(path)


@contextmanager
def unset_condition(m):
    def only_existing_bias(module,inputs,output):
        return module.bias.to(output.dtype).expand_as(output).clone()
    hooks=[layer.register_forward_hook(only_existing_bias) for layer in (m.prop_nn,m.sym_nn)]
    try:
        yield
    finally:
        for hook in hooks:
            hook.remove()


def set_arm(m,arm):
    modes=("T0","T0equal","T1","T2","T3","pretrain")
    if arm not in modes:
        raise ValueError(arm)
    condition=("prop_nn.","sym_nn.")
    top=tuple(f"{stream}.{i}." for stream,blocks in (("blocks_1",m.blocks_1),("blocks_2",m.blocks_2))
              for i in range(len(blocks)-2,len(blocks)))
    for k,p in m.named_parameters():
        active=arm not in {"T2","T3"} or k.startswith(condition) or (
            arm=="T3" and k.startswith(top+("linear.","ln_f.","head.")))
        p.requires_grad_(active)
    return [k for k,p in m.named_parameters() if p.requires_grad]


def batch_pack(rows,stats=None):
    conditional=stats is not None
    ids=[[BOS,*[STOI[w] for w in r["SLICES"].split()],EOS] for r in rows]
    if any(len(t)-1>WINDOW or EOS in t[1:-1] or BOS in t[1:] for t in ids):
        raise ValueError("illegal body/EOS length")
    length=torch.tensor([len(t)-1 for t in ids],dtype=torch.long)
    horizon=int(length.max())
    x=torch.tensor([t[:-1]+[EOS]*(horizon-len(t)+1) for t in ids],dtype=torch.long)
    y=torch.tensor([t[1:]+[EOS]*(horizon-len(t)+1) for t in ids],dtype=torch.long)
    keep=torch.arange(horizon)[None,:]<length[:,None]
    if conditional:
        p=torch.tensor([[(float(r["Energy"])-stats["mean"])/stats["sd"]] for r in rows],dtype=torch.float32)
        s=F.one_hot(torch.tensor([SYSTEMS.index(r["Crystal_System"]) for r in rows]),num_classes=7).float()
    else:
        # Interface tensors supplied to the mandatory projections. Their data-dependent terms
        # are excluded by unset_condition, including if an upstream caller perturbs them.
        p=torch.zeros((len(rows),1),dtype=torch.float32)
        s=torch.zeros((len(rows),7),dtype=torch.float32)
    return x,y,p,s,keep,length


def sequence_loss(logits,targets,keep):
    targets=targets.masked_fill(~keep,-100)
    return F.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),targets.flatten(),reduction="sum",
                           ignore_index=-100)/keep.sum()


def cpu_audit(seed):
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    m=model().eval()
    initial=HERE/"init"/f"seed{seed}_untrained.pt"
    if not initial.exists():
        save_weight(initial,m)
    torch.manual_seed(seed)
    rebuilt=model().eval()
    assert all(torch.equal(x,rebuilt.state_dict()[k]) for k,x in m.state_dict().items())
    rebound=model().eval()
    rebound.load_state_dict(read_weight(initial),strict=True)
    del rebuilt
    assert all(torch.equal(x,rebound.state_dict()[k]) for k,x in m.state_dict().items())
    one=[{"SLICES":"Si 0 0 +oo 0 0 o+o 0 0 oo+"}]
    x,y,p,s,keep,length=batch_pack(one)
    raw=torch.zeros((1,1))
    sym=torch.eye(7)[:1]
    with torch.no_grad(),unset_condition(m):
        a=m(x,prop=raw,sym=sym)[0]
        b=m(x,prop=raw+9.7,sym=sym.roll(1,-1))[0]
        assert torch.equal(a,b), "Incoming condition affects null logits"
        changed=x.clone()
        changed[:,-1]=BOS
        assert (a[:,:-1]-m(changed,prop=raw,sym=sym)[0][:,:-1]).abs().max().item()<=1e-7
    with torch.no_grad():
        out1=m(x,prop=raw,sym=sym)[0]
        condition_delta=float((out1-m(x,prop=raw+2,sym=sym)[0]).abs().max())
        assert condition_delta>1e-6
        xx,yy,_,_,mask,_=batch_pack([one[0],{"SLICES":"C 0 0 +oo"}])
        z=m(xx,prop=raw.expand(2,1),sym=sym.expand(2,7))[0]
        bb=yy.clone()
        bb[~mask]=BOS
        assert torch.equal(sequence_loss(z,yy,mask),sequence_loss(z,bb,mask))
        ds=SliceDataset(None,[z["SLICES"] for z in one],VOCAB,WINDOW,[[0]],["triclinic"])
        assert ds.stoi==STOI and torch.equal(ds[0][0][:x.shape[1]],x[0]) and torch.equal(ds[0][1][:y.shape[1]],y[0])
    with unset_condition(m):
        seq=m(x,prop=p,sym=s)[0].float()
        loss=sequence_loss(seq,y,keep)
        loss.backward()
    assert m.prop_nn.weight.grad is None and m.sym_nn.weight.grad is None
    assert m.prop_nn.bias.grad.abs().sum()>0 and m.sym_nn.bias.grad.abs().sum()>0
    m.zero_grad(set_to_none=True)
    contracts={}
    for arm in ("T0","T1","T2","T3"):
        keys=set_arm(m,arm)
        contracts[arm]=dict(params=sum(p.numel() for p in m.parameters() if p.requires_grad),names=keys)
        if arm in {"T2","T3"}:
            with torch.enable_grad():
                sequence_loss(m(x,prop=raw,sym=sym)[0],y,keep).backward()
            assert {k for k,p in m.named_parameters() if p.grad is not None}==set(keys)
            m.zero_grad(set_to_none=True)
    histories=[]
    for old_seed in (42,43,44):
        base=ROOT/f"experiments/baseline_eform_seed{old_seed}"
        m1=P17/f"runs/eform/{old_seed}/M1"
        evidence=read(base/"metrics.json")
        assert evidence["objective"]=="eform" and evidence["seed"]==old_seed and evidence["train_ce"]
        base_path=base/"baseline.pt"
        continuation=m1/"model.pt"
        for kind,wp in (("P14=P17 M0",base_path),("P17 M1",continuation)):
            old=read_weight(wp)
            rebound.load_state_dict(old,strict=True)
            histories.append(dict(arm=kind,seed=old_seed,path=str(wp.relative_to(ROOT)),sha256=digest(wp),
                strict_load=True,supervised=True,
                equals_pristine=all(torch.equal(t,m.state_dict()[k]) for k,t in old.items())))
    dump(HERE/"data_manifest/initialization_lock.json",dict(seed=seed,mode="fresh upstream CPU initialization",
         pristine_checkpoint=str(initial.relative_to(HERE)),weight_sha256=digest(initial),
         upstream_files={k:digest(UP/k) for k in ("model.py","dataset.py","utils.py")},
         torch=str(torch.__version__),model_settings=SETTINGS,parameters=sum(p.numel() for p in m.parameters()),
         external_condition_invariance_max=0.0,conditional_property_delta=condition_delta,
         strict_roundtrip=True,causal_and_pad_mask_pass=True,unconditional_no_property_or_symmetry_weight_gradient=True,
         cpu_reinitialize_bitwise=True,archive_history=histories,arm_parameters=contracts))
    print("INITIALIZATION PASS",SETTINGS, {k:v["params"] for k,v in contracts.items()},flush=True)


if __name__=="__main__":
    cpu_audit(42)
