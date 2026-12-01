"""Secondary CPU mechanism check after the paired scientific table is fixed."""
import json
import os
from pathlib import Path

import torch

from core import HERE, build, dump, read, sha, tensors, vocab_for


def contrast(full, alternative, actual_positions):
    change=(alternative-full)[actual_positions]
    top_a=full.argmax(-1)
    top_b=alternative.argmax(-1)
    return dict(logit_rms=change.square().mean().sqrt().item(),logit_max=change.abs().max().item(),
                changed_argmax=int(((top_a!=top_b)&actual_positions).sum()),tokens=int(actual_positions.sum()))


def check(seed,arm):
    s=read(HERE/"configs/normalization_train_only.json")
    model,_=build("joint",seed,arm,s)
    folder=HERE/"runs/joint"/str(seed)/arm
    weights=folder/"model.pt"
    assert sha(weights)==read(folder/"training.json")["weight_sha"]
    model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True),strict=True)
    model.eval()
    x,y,p,sys=tensors("val","joint",seed)
    x,y,p,sys=x[:8,:128],y[:8,:128],p[:8],sys[:8]
    eos=vocab_for("joint",seed)["<"]
    active=(y.eq(eos).cumsum(-1)-y.eq(eos).long()).eq(0)
    with torch.inference_mode():
        normal=model(x,prop=p,sym=sys)[0]
        bypassed=model(x,prop=p,sym=sys,enabled=False)[0]
        diagnosis={"turn_off_branch":contrast(normal,bypassed,active)}
        for j,attribute in enumerate(("formation_energy_per_atom","band_gap")):
            changed=p.clone()
            changed[:,j]+=0.5
            original_raw,_,mask=model.memory(p,None)
            _,replacement,_=model.memory(changed,None)
            handle=model.memory.register_forward_hook(lambda module, inputs, output:
                                                       (original_raw,replacement,mask))
            try:
                revised=model(x,prop=p,sym=sys)[0]
            finally:
                handle.remove()
            diagnosis["memory_only_plus_half_"+attribute]=contrast(normal,revised,active)
    return dict(seed=seed,arm=arm,**diagnosis)


def raw_identity():
    output=[]
    for left,right in (("M2","M1"),("M3","M2"),("M3","M4")):
        for decoder in ("C0","C2"):
            count=0
            total=0
            for seed in (42,43,44):
                paths=[HERE/"runs/joint"/str(seed)/model/"generation" for model in (left,right)]
                for batch in range(5):
                    a,b=([json.loads(l) for l in (p/f"{decoder}_{batch}.jsonl").read_text().splitlines()] for p in paths)
                    for u,v in zip(a,b,strict=True):
                        assert (u["rng_seed"],u["candidate_id"],u["condition"])==(v["rng_seed"],v["candidate_id"],v["condition"])
                        total+=1
                        count+=int(u["token_ids"]==v["token_ids"])
            output.append(dict(arm=left,baseline=right,decoder=decoder,exact=count,n=total))
    return output


if __name__=="__main__":
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    torch.set_num_threads(1)
    results=[check(seed,arm) for seed in (42,43,44) for arm in ("M2","M3")]
    identity=raw_identity()
    assert not torch.cuda.is_initialized()
    dump(HERE/"data/condition_path_audit.json",dict(controls=results,identity=identity,
                                           scope="post-hoc mechanism check; held validation prefixes; no resampling"))
    print("PASS: extension-only condition perturbation and exact trajectory identity")
