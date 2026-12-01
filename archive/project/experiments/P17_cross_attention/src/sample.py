"""Generate all paired C0/C2 arms through the fixed P16 decoder."""
import argparse
import json
import os
import time

import torch

from core import (HERE, PLAN, TASKS, build, dump, path_base, read, sha, tensors, vocab_for)
from train import measure
from constraints import Grammar
import generate as p16
from kv import KVDecoder

PAIRS = ("M0","M1","M2","M3")
CACHE_CEILING = 1e-4


def environment():
    assert os.environ["CUDA_VISIBLE_DEVICES"] in {"3","4"}
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)=="NVIDIA H20"
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False


def historical(task,seed):
    with (path_base(task,seed)/"samples.jsonl").open() as f:
        return [json.loads(line) for line in f]


def load(task,seed,arm):
    s=read(HERE/"configs/normalization_train_only.json")
    net,prov=build(task,seed,arm,s)
    digest=prov["weight_sha256"]
    if arm!="M0":
        folder=HERE/"runs"/task/str(seed)/arm
        digest=read(folder/"training.json")["weight_sha"]
        assert sha(folder/"model.pt")==digest
        net.load_state_dict(torch.load(folder/"model.pt",map_location="cpu",weights_only=True),strict=True)
    return net.eval().to("cuda:0"),digest


@torch.inference_mode()
def parity():
    details=[]
    for arm in ("M0","M2","M3"):
        task,seed="joint",42
        net,_=load(task,seed,arm)
        g=Grammar(vocab_for(task,seed))
        rows=historical(task,seed)[:4]
        rng=2711239000+PAIRS.index(arm)
        tokens,p,s=p16.p15.inputs(rows,g)
        proposal=torch.randint(len(g.stoi),(len(rows),47),device=tokens.device)
        padded=torch.cat((tokens,proposal),dim=-1)
        netout=net(padded,prop=p,sym=s)[0]
        cache=KVDecoder(net)
        cached=torch.cat([cache(padded[:,:i+1],p,s)[0] for i in range(len(padded[0]))],dim=1)
        error=(netout-cached).abs().max().item()
        receipt=dict(arm=arm,prefix_logit_max=error)
        for decoder in PLAN["decoders"]:
            baseline,_=p16.decode(net,g,rows,rng,decoder)
            start=time.monotonic()
            with_cache,_=p16.decode(KVDecoder(net),g,rows,rng,decoder)
            torch.cuda.synchronize()
            receipt[decoder+"_exact"]=baseline==with_cache
            receipt[decoder+"_cached_seconds"]=time.monotonic()-start
            receipt[decoder+"_matching_tokens"]=sum(sum(x==y for x,y in zip(v,w)) for v,w in zip(baseline,with_cache))
        details.append(receipt)
        print(receipt,flush=True)
        del net
    enabled=all(x["prefix_logit_max"]<=CACHE_CEILING and all(x[d+"_exact"] for d in PLAN["decoders"]) for x in details)
    dump(HERE/"configs/kv_parity.json",dict(cache=enabled,checks=details,tolerance=CACHE_CEILING,
                                          fallback="P16 full-prefix for all models if any case fails"))


def timings_and_samples(task,seed,arm):
    net,digest=load(task,seed,arm)
    grammar=Grammar(vocab_for(task,seed))
    source=historical(task,seed)
    cfg=read(HERE/"configs/kv_parity.json")
    decoder_mode=cfg["cache"]
    folder=HERE/"runs"/task/str(seed)/arm
    output=folder/"generation"
    output.mkdir(parents=True)
    props=PLAN["sample_count"]
    test=tuple(x.to("cuda:0") for x in tensors("test",task,seed))
    analysis=measure(net,test,grammar.stoi["<"],diagnose=True)
    dump(output/"heldout_condition_response.json",analysis)
    assert p16.PLAN["horizon"]==PLAN["horizon"] and p16.PLAN["t"]==PLAN["temperature"]
    assert p16.PLAN["k"]==PLAN["top_k"] and p16.PLAN["p"]==PLAN["top_p"]
    clock={}
    for batch in range(0,props,PLAN["sample_batch"]):
        idx=batch//PLAN["sample_batch"]
        seed_sample=PLAN["sampling_seed_base"]+TASKS.index(task)*1000+seed*10+idx
        cases=source[batch:batch+PLAN["sample_batch"]]
        decoders=PLAN["decoders"] if idx%2==0 else list(reversed(PLAN["decoders"]))
        for dec in decoders:
            torch.cuda.synchronize()
            start=time.monotonic()
            model=KVDecoder(net) if decoder_mode else net
            ids,receipts=p16.decode(model,grammar,cases,seed_sample,dec)
            torch.cuda.synchronize()
            elapsed=time.monotonic()-start
            log=output/f"{dec}_{idx}.jsonl"
            temp=log.with_suffix(".partial")
            with temp.open("x") as f:
                for prev,x,receipt in zip(cases,ids,receipts,strict=True):
                    row=p16.p15.readout(prev,grammar.itos,x,dec,receipt,seed_sample)
                    row.update(sample_id=f"{task}:{seed}:{arm}:{dec}:{prev['candidate_id']:03d}",
                               task=task,train_seed=seed,model_arm=arm,batch=idx,weight_sha=digest)
                    f.write(json.dumps(row,allow_nan=False)+"\n")
            temp.rename(log)
            clock[f"{dec}_{idx}"]=elapsed
    dump(output/"timing.json",dict(gpu=os.environ["CUDA_VISIBLE_DEVICES"],no_early_stopping=True,
                                    cache=decoder_mode,seconds=clock,weight_sha=digest))
    print(f"GEN {task} {seed} {arm} {sum(clock.values()):.2f} s",flush=True)


def main():
    arg=argparse.ArgumentParser()
    arg.add_argument("--parity",action="store_true")
    arg.add_argument("--task",choices=TASKS)
    arg.add_argument("--seed",type=int)
    arg.add_argument("--arm",choices=(*PAIRS,"M4"))
    a=arg.parse_args()
    environment()
    if a.parity:
        parity()
    else:
        timings_and_samples(a.task,a.seed,a.arm)


if __name__=="__main__":
    main()
