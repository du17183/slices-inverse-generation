"""Matched fixed-weight and one selected intervention on the frozen K=2 backbone."""
import argparse
from collections import Counter
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from arch46 import Replica
from data45 import ROLES, aux_targets, batch
from mtp45 import ce
from objectives48 import combine, schedule_weights
from resources48 import device, guard, sync
from study48 import DATA, HISTORY, PLAN, RUNS, SCHEDULE, START_SHA, WEIGHTS, data, dump, get, sha
from train45 import optimizer, record, store


def inputs(rows, target_device):
    x,y,roles,p,s,flip = batch(rows)
    return tuple(v.to(target_device) for v in (x,y,roles,p,s,aux_targets(y,flip)[0]))


def seed_model(dev):
    seed = PLAN["training_seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    return Replica("M3", PLAN["seed"]).to(dev)


def losses(model, x, y, p, s, y2):
    logits, (future,), _ = model(x,p,s,aux=True)
    return ce(logits,y), ce(future,y2)


@torch.inference_mode()
def validate(model, val, dev):
    model.eval()
    sums = Counter()
    counts = Counter()
    for start in range(0,len(val),PLAN["batch"]):
        x,y,roles,p,s,y2 = inputs(val[start:start+PLAN["batch"]],dev)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            z, (f,), _ = model(x,p,s,aux=True)
        z = F.cross_entropy(z.float().transpose(1,2),y,ignore_index=-100,reduction="none")
        f = F.cross_entropy(f.float().transpose(1,2),y2,ignore_index=-100,reduction="none")
        valid = y.ne(-100)
        splits = {"H1":valid, "long":valid&(valid.sum(1,keepdim=True)>=PLAN["long_tokens"]),
                  **{name:roles==code for code,name in enumerate(ROLES)}}
        for field,mask in splits.items():
            sums[field] += float(z[mask].sum())
            counts[field] += int(mask.sum())
        sums["H2"] += float(f.sum())
        counts["H2"] += int(y2.ne(-100).sum())
    model.train()
    return dict(nll={k:sums[k]/n if n else None for k,n in counts.items()},labels=counts)


def update(model, opt, rows, dev, method, weight):
    begin = sync()
    x,y,_,p,s,y2 = inputs(rows,dev)
    opt.zero_grad(set_to_none=True)
    pre = sync()
    with torch.autocast("cuda",dtype=torch.bfloat16):
        h1,h2 = losses(model,x,y,p,s,y2)
        joint = .5 * (h1 + weight*h2)
    forward = sync()
    detail = None
    if method in ("GP","Gate","Norm"):
        parameters = tuple(model.parameters())
        h1g = torch.autograd.grad(h1,parameters,retain_graph=True,allow_unused=True)
        h2g = torch.autograd.grad(h2,parameters,allow_unused=True)
        grad, metrics = combine(h1g,h2g,method,weight)
        for param,value in zip(parameters,grad,strict=True):
            param.grad = value
        detail = dict(zip(("main_sq","aux_sq","dot","cosine","aux_scale","projection"),metrics.tolist(),strict=True))
    else:
        joint.backward()
    backward = sync()
    gradnorm = torch.nn.utils.clip_grad_norm_(model.parameters(),PLAN["gradient_clip"],error_if_nonfinite=True)
    opt.step()
    end = sync()
    return dict(loss=float(joint.detach()),next_nll=float(h1.detach()),future_nll=float(h2.detach()),lambda2=float(weight),
         input_tokens=int(y.ne(-100).sum()),future_labels=int(y2.ne(-100).sum()),gradient_norm=float(gradnorm),
         step_s=end-begin,setup_s=pre-begin,forward_s=forward-pre,backward_s=backward-forward,
         optimizer_s=end-backward,gradient_projection=detail)


def run(arm, smoke=False):
    dev = device()
    model = seed_model(dev)
    opt = optimizer(model)
    started = time.monotonic()
    parent = RUNS / (f"smoke_{arm}" if smoke else arm)
    parent.mkdir()
    train = get("A_train")
    selection = set(data(DATA/"prepared.json")["holdout_groups"]["dev"])
    val = [r for r in get("A_val") if r["group"] in selection]
    order = np.load(SCHEDULE,allow_pickle=False)
    assert len(order) == PLAN["updates"]
    n2 = np.array([sum(len(train[int(i)]["ids"])-2 for i in row) for row in order],dtype=np.int64)
    actual = order[:PLAN["smoke_updates"]] if smoke else order
    milestones = {len(actual)} if smoke else set(PLAN["milestones"])
    if arm in ("S", "Reverse"):
        fs,rs,correction = schedule_weights(n2)
        weights = fs if arm == "S" else rs
        dump(parent/"schedule.json",dict(correction=correction,weights=weights.tolist(),n2=n2.tolist(),
             effective_mean=float(np.average(weights,weights=n2))))
    else:
        weights = np.full(len(order),WEIGHTS.get(arm,1.))
    target_time = data(HISTORY["W4"] / "receipt.json")["counts"]["step_s"] if arm == "GP" else None
    matched = None
    counters = Counter()
    curve = {}
    torch.cuda.reset_peak_memory_stats()

    def save(step):
        q = parent / f"step_{step}"
        q.mkdir()
        curve[str(step)] = validate(model,val,dev)
        dump(q/"validation.json",curve[str(step)])
        if step:
            store(model,opt,q)
            torch.save(torch.cuda.get_rng_state(),q/"cuda_rng.pt")
        print(arm,step,curve[str(step)]["nll"],flush=True)

    if not smoke:
        save(0)
    with (parent/"updates.jsonl").open("x",buffering=1) as stream:
        for step,rows in enumerate(actual,1):
            if (step-1)%25 == 0:
                guard()
            entry = update(model,opt,[train[int(i)] for i in rows],dev,arm,weights[step-1])
            assert entry["future_labels"] == n2[step-1]
            counters.update({k:v for k,v in entry.items() if k.endswith(("_s","labels","tokens"))})
            record(stream,dict(step=step,lr=opt.param_groups[0]["lr"],**entry))
            clock = target_time is not None and matched is None and (counters["step_s"]>=target_time or step==len(actual))
            if clock:
                matched = step
            if step in milestones or clock:
                save(step)
    guard()
    if not smoke:
        assert counters["input_tokens"]==9266069 and counters["future_labels"]==9202069
    dump(parent/"receipt.json",dict(arm=arm,smoke=smoke,seed=42,initial_sha=START_SHA,schedule_sha=sha(SCHEDULE),
         updates=len(actual),counts=dict(counters),validation=curve,wall_s=time.monotonic()-started,
         matched_step=matched,peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
         loss="(H1 + lambda H2)/2; optional gradient-only shared modification",tokens_per_s=counters["input_tokens"]/counters["step_s"]))


if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("arm",choices=("W1","W3","S","Reverse","GP","Norm","Gate"))
    cli.add_argument("--smoke",action="store_true")
    arguments=cli.parse_args()
    run(arguments.arm,arguments.smoke)
