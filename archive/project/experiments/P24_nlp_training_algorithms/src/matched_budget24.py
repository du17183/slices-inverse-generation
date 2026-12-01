"""Budget-matched sensitivity using the locked seed and original per-step ratios."""
import argparse
import json
import time

import torch
from torch import nn

from common24 import HERE, read, write
from model24 import PLAN, TASK, SEED, data, eos_id, groups, load_m1, optimizer
from pilot24 import assert_exclusive, environment, lr_at, validation
from training_objectives import genuine_targets, objective, suffix_mask


def measured(arm, use, mode, limit, train, val, indices, keys, eos):
    original=HERE/"runs"/str(SEED)/arm
    history=[json.loads(row) for row in (original/"train.jsonl").read_text().splitlines()]
    model,_=load_m1(TASK,SEED)
    model.cuda().train()
    opt=optimizer(model)
    torch.manual_seed(PLAN["dropout_seed"])
    torch.cuda.manual_seed(PLAN["dropout_seed"])
    elapsed=0.
    supervised=exposures=0
    steps=[]
    for stats,index in zip(history,indices):
        if stats["step"] % 30 == 1:
            assert_exclusive(use)
        if mode=="equal_train_time" and steps and elapsed >= limit:
            break
        x,y,props,sym=(source[index] for source in train)
        valid=genuine_targets(y,eos)
        mask=torch.ones_like(valid) if arm=="M0" else suffix_mask(valid,stats["prefix_tenths"])
        real=mask & valid
        n=int(real.sum())
        if mode=="equal_real_tokens" and supervised+n>limit:
            drop=(real.flatten().cumsum(0) > limit-supervised).reshape_as(mask) & real
            mask = mask & ~drop
            n=int((mask & valid).sum())
        for group in opt.param_groups:
            group["lr"]=lr_at(stats["step"])
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        t0=time.monotonic()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if arm=="M0" and int(mask.sum())==mask.numel():
                loss=model(x,targets=y,prop=props,sym=sym)[1]
            else:
                logits=model(x,prop=props,sym=sym)[0]
                loss=objective(logits,y,mask)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),PLAN["optimizer"]["clip"],error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize()
        elapsed+=time.monotonic()-t0
        supervised+=n
        exposures+=len(y)
        steps.append({"step":stats["step"],"train_s":elapsed,"supervised":supervised,"loss":float(loss)})
        if mode=="equal_real_tokens" and supervised==limit:
            break
    if not steps:
        raise RuntimeError("matched run did not take a step")
    if mode=="equal_real_tokens" and supervised!=limit:
        raise RuntimeError("supervised cap not reached")
    metrics, rows=validation(model,val,keys,eos)
    return dict(arm=arm,mode=mode,steps=len(steps),target=limit,performed=steps,supervised=supervised,
                train_s=elapsed,exposures=exposures,metrics=metrics,groups=rows,gpu=use)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--card",type=int,required=True)
    args=parser.parse_args()
    start=time.monotonic()
    use=environment(args.card)
    train,val=[tuple(x.cuda() for x in data(split)) for split in ("train","val")]
    indices=torch.tensor(read(HERE/"data/pilot_batch_order.json"),device="cuda")
    metrics={name:read(HERE/"runs"/str(SEED)/name/"training.json") for name in PLAN["arms"]}
    limits={"equal_real_tokens":min(r["final"]["real_supervised_tokens"] for r in metrics.values()),
            "equal_train_time":min(r["train_s"] for r in metrics.values())}
    for mode,count in limits.items():
        for arm in PLAN["arms"]:
            result=measured(arm,use,mode,count,train,val,indices,groups("val"),eos_id())
            write(HERE/"data"/f"{mode}_{arm}.json",result)
            print(mode,arm,{k:result[k] for k in ("steps","supervised","train_s")},flush=True)
    write(HERE/"data/matched_gpu_receipt.json",dict(seconds=time.monotonic()-start,limits=limits,gpu=use))


if __name__=="__main__":
    main()
