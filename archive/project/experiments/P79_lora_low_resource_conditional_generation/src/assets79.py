"""Authenticate and locate every historical and new inference snapshot."""
import statistics

import numpy as np
import torch

from common79 import ARMS, OPTIONS, OLD, OUT, P77, P78, checkpoint, dump, load_training, read, sha
from data45 import START, START_SHA, STOI, get
from lora79 import make
from train79 import STEPS, weights_digest
from trainx import SCHEDULE


def check_historical():
    archived=read(P78/"manifests/historical_training_cost.json")
    sealed=read(P77/"manifests/checkpoints.json")
    base_seed=read(OLD/"configs/design.json")
    assert base_seed["seed"]==OPTIONS["train_seed"] and base_seed["lr"]==OPTIONS["lr"]
    assert base_seed["betas"]==OPTIONS["betas"] and base_seed["train_batch"]==OPTIONS["batch"]
    assert base_seed["weight_decay"]==OPTIONS["weight_decay"]
    assert base_seed["gradient_clip"]==OPTIONS["clip"]
    d,t=load_training("D100")
    assert [(r["group"],r["energy"],r["ids"]) for r in d]==[(r["group"],r["energy"],r["ids"]) for r in get("A_train")]
    assert np.array_equal(t,np.load(SCHEDULE,allow_pickle=False))
    assert sha(START)==START_SHA and len(STOI)==183
    result={}
    for label,old in (("B1","A1"),("B2","A2")):
        m=make(label)
        for s in STEPS:
            p=checkpoint(old,s)
            h=sha(p)
            q=archived[f"{old}s{s:04}"]
            assert h==sealed[f"training/{old}/step_{s}.pt"]["sha256"]==q["checkpoint_sha"]
            assert q["step"]==s and q["training_seed"]==OPTIONS["train_seed"]
            if not s:
                z=torch.load(p,weights_only=True,map_location="cpu")
                assert set(z["model"])==set(m.state_dict())
                assert all(torch.equal(w,z["model"][k]) for k,w in m.state_dict().items())
                del z
            result[f"{label}s{s:04}"]=q | {"arm":label,"path":str(p),"sha256":h,"temperature":.9}
        del m
    dump(OUT/"manifests/historical_reuse.json",result)
    print("Verified historical initialization, train order, and",len(result),"immutable checkpoints")


def frozen(temperature=.9):
    return dict(arm="F1" if temperature==1.08 else "F0",step=0,temperature=temperature,sha256=START_SHA,
                path=str(START),synchronized_event_s=0.)


def trained(arm, step=500, equal=False):
    if not step and not equal:
        return frozen()
    if arm in ("B1","B2"):
        return read(OUT/"manifests/historical_reuse.json")[f"{arm}s{step:04}"]
    root=OUT/"training"/arm
    if equal:
        p=root/"equal.pt"
        q=read(root/"equal.json")
        step=q["step"]
    else:
        p=root/f"step_{step}.pt"
        q=read(root/f"resources_{step}.json")
    r=q["totals"]
    return dict(arm=arm,step=step,temperature=.9,sha256=sha(p),path=str(p),exposures=r["exposures"],
                generation_tokens=r["tokens"],auxiliary_labels=r["auxiliary_tokens"],
                synchronized_event_s=r["gpu_event_s"],synchronized_update_wall_s=r["step_wall_s"],
                held_to_save_s=q["process_elapsed_s"],peak_allocated_bytes=q["peak_allocated"],
                peak_reserved_bytes=q["peak_reserved"],validation=read(root/f"validation_{step}.json") if not equal else None)


if __name__=="__main__":
    torch.set_num_threads(1)
    check_historical()
