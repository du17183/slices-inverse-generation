"""Fixed-budget four-arm unlikelihood pilot on a single exclusive GPU."""
import argparse
from collections import Counter
import json
import math
import os
import subprocess
import time

import numpy as np
import torch

from common25 import CFG, HERE, digest, jsonl, save_rows, write, read
from model24 import data, groups, load_m1, optimizer
from pilot24 import validation
from training_objectives import genuine_targets, objective
from ul_data25 import model_pool, real_data, top_labels
from negative25 import negative_mass

TASK, SEED = CFG["initial_task"], CFG["seed"]
UL = CFG["ul"]
ARMS=("U0","U1","U2","U3")


def gpu_gate(card):
    if not read(HERE/"data/cpu_contract.json")["passed"]:
        raise RuntimeError("CPU contract")
    for seed in (42,43,44):
        receipt=read(HERE/"data"/f"negative_cpu_{seed}.json")
        assert receipt["top"]["false_gold_positives"]==0
        assert receipt["top"]["labelled_positions"]>=UL["negative_quality_min_labels"]
        assert receipt["rollout"]["localized"]>=UL["min_rollout_localized"]
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=str(card):
        raise RuntimeError("card mismatch")
    query=subprocess.check_output(["nvidia-smi","-i",str(card),
        "--query-gpu=index,name,uuid,memory.used,utilization.gpu","--format=csv,noheader,nounits"],text=True)
    index,name,uuid,used,busy=map(str.strip,query.strip().split(","))
    info=dict(index=card,uuid=uuid,name=name,initial_used_mib=int(used),initial_utilization_pct=int(busy),
        torch=torch.__version__)
    if int(index)!=card or name!="NVIDIA H20" or int(used)>30 or int(busy)!=0:
        raise RuntimeError(f"not an idle H20 {query}")
    exclusive(info, expect_self=False)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)==name
    assert str(torch.cuda.get_device_properties(0).uuid).lower()==uuid.removeprefix("GPU-").lower()
    return info


def exclusive(info,expect_self=True):
    pids=subprocess.check_output(["nvidia-smi","-i",str(info["index"]),
        "--query-compute-apps=pid","--format=csv,noheader,nounits"],text=True).split()
    allowed={str(os.getpid())} if expect_self else set()
    if not set(pids)<=allowed:
        raise RuntimeError(f"external processes appeared: {pids}")


def lr(step):
    opt=CFG["optimizer"]
    if step<=opt["warmup"]:
        return opt["lr"]*step/opt["warmup"]
    t=(step-opt["warmup"]-1)/(UL["updates"]-opt["warmup"]-1)
    return opt["floor"]+(opt["lr"]-opt["floor"])*(.5+.5*math.cos(math.pi*t))


def schedules(n,count,seed):
    generator=np.random.default_rng(CFG["crossfit_seed"]+seed)
    def stream(length,batch):
        needed=UL["updates"]*batch
        order=np.concatenate([generator.permutation(length) for _ in range(math.ceil(needed/length))])
        return torch.as_tensor(order[:needed].reshape(UL["updates"],batch))
    return stream(n,UL["true_batch"]),stream(count,UL["rollout_batch"])


def serialize_train_inputs(tr,rows,roll,eos,bos):
    negative=torch.zeros((2,len(tr[0]),tr[0].shape[1]),dtype=torch.long)
    flags=torch.zeros_like(negative,dtype=torch.bool)
    for r in rows:
        for v in r["selected"]:
            i,j=r["row"],v["pos"]
            negative[0,i,j],negative[1,i,j]=v["random"],v["high"]
            flags[:,i,j]=True
    assert torch.equal(flags[0],flags[1])
    assert ((negative!=tr[1])|~flags).all()
    rx=torch.full((len(roll),tr[0].shape[1]),eos,dtype=torch.long)
    rt=torch.zeros_like(rx)
    rf=torch.zeros_like(rx,dtype=torch.bool)
    provenance=[]
    for i,r in enumerate(roll):
        rx[i,0]=bos
        x=r["body"][:-1]
        rx[i,1:len(x)+1]=torch.tensor(x)
        src=int(r["row"])
        provenance.append(src)
        if r["negative"]:
            pos=r["negative"]["pos"]
            assert pos>=r["prefix"] and r["body"][pos]==r["negative"]["token"]
            rt[i,pos]=r["negative"]["token"]
            rf[i,pos]=True
        assert torch.equal(rx[i,:r["prefix"]+1],tr[0][src,:r["prefix"]+1])
    return negative,flags,rx,rt,rf,torch.as_tensor(provenance)


def train(arm,schedule,cuda_data,info,dest):
    tr,val,real,negative,flags,rx,rt,rf,source,eos=cuda_data
    main,roll=schedule
    out=dest/arm
    out.mkdir(parents=True)
    model,receipt=load_m1(TASK,SEED)
    model.cuda()
    opt=optimizer(model)
    torch.manual_seed(CFG["sampling_seed"]+1042)
    torch.cuda.manual_seed(CFG["sampling_seed"]+1042)
    keys=groups("val")
    base,base_rows=validation(model,val,keys,eos)
    write(out/"validation_000.json",dict(metrics=base,groups=base_rows))
    result=[]
    timings=[]
    observed=Counter()
    start=time.monotonic()
    for i,(m,r) in enumerate(zip(main,roll,strict=True),1):
        if i%40==1:
            exclusive(info)
        x,y,props,sys=(d[m] for d in tr)
        roll_src=source[r]
        if arm in ("U1","U2"):
            k=ARMS.index(arm)-1
            tid,mask=negative[k,m],flags[k,m]
        elif arm=="U3":
            tid,mask=rt[r],rf[r]
        else:
            tid,mask=negative[0,m],torch.zeros_like(flags[0,m])
        sample_x=torch.cat((x,rx[r]),0)
        p=torch.cat((props,tr[2][roll_src]),0)
        s=torch.cat((sys,tr[3][roll_src]),0)
        for slot in opt.param_groups:
            slot["lr"]=lr(i)
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        started=time.monotonic()
        with torch.autocast("cuda",dtype=torch.bfloat16):
            logits=model(sample_x,prop=p,sym=s)[0]
            real_logits,roll_logits=logits.split((len(m),len(r)))
            native=objective(real_logits,y,real[m])
            neg_logits=roll_logits if arm=="U3" else real_logits
            numer=negative_mass(neg_logits,tid,mask)
            n=real[m].sum()
            loss=native+UL["main_lambda"]*numer/n
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),CFG["optimizer"]["clip"],error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize()
        timings.append(time.monotonic()-started)
        observed["real"]+=int(n)
        observed["labels"]+=int(mask.sum())
        observed["forward"]+=sample_x.numel()
        observed["real_samples"]+=len(m)
        observed["rollout_samples"]+=len(r)
        result.append(dict(step=i,loss=float(loss.detach()),mle=float(native.detach()),
                   ul_sum=float(numer.detach()),negative_positions=int(mask.sum()),
                   grad_norm=float(norm),train_s=sum(timings),**observed))
        if i%40==0:
            metrics,rows=validation(model,val,keys,eos)
            write(out/f"validation_{i:03}.json",dict(metrics=metrics,groups=rows,step=i,cumulative=dict(observed)))
            print(arm,i,metrics["full"]["nll"],metrics["eos"]["nll"],flush=True)
    weights=out/"model.pt"
    torch.save(model.state_dict(),weights.with_suffix(".partial"))
    weights.with_suffix(".partial").rename(weights)
    save_rows(out/"updates.jsonl",result)
    write(out/"training.json",dict(arm=arm,steps=i,seed=SEED,optimizer=CFG["optimizer"],train_s=sum(timings),
        wall_s=time.monotonic()-start,initial=receipt,weight_sha=digest(weights),gpu=info,baseline=base,
        final=metrics,cumulative=dict(observed),
        mean_ul_per_selected=sum(x["ul_sum"] for x in result)/observed["labels"] if observed["labels"] else None))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--card",type=int,required=True)
    args=ap.parse_args()
    start=time.monotonic()
    info=gpu_gate(args.card)
    write(HERE/"data/gpu_initial.json",info)
    model,receipt,grammar=model_pool(SEED)
    tr,lengths=real_data(SEED)
    teacher=time.monotonic()
    rows,summary=top_labels(model.cuda(),grammar,tr,lengths,list(range(len(lengths))),SEED)
    del model
    teacher=time.monotonic()-teacher
    save_rows(HERE/"data/negatives_full_42.jsonl",rows)
    roll=jsonl(HERE/"data/rollouts_cpu_42.jsonl")
    write(HERE/"data/negatives_full_42.json",dict(**summary,seconds=teacher,model=receipt))
    assert summary["labelled_positions"]>=UL["negative_quality_min_labels"]
    eos,bos=grammar.stoi["<"],grammar.stoi[">"]
    arrays=serialize_train_inputs(tr,rows,roll,eos,bos)
    real=genuine_targets(tr[1],eos)
    schedule=schedules(len(tr[0]),len(roll),SEED)
    write(HERE/"data/ul_exposure.json",dict(real=schedule[0].tolist(),rollout=schedule[1].tolist(),
        real_count=dict(Counter(schedule[0].flatten().tolist())),
        rollout_count=dict(Counter(schedule[1].flatten().tolist()))))
    tr=tuple(a.cuda() for a in tr)
    val=tuple(a.cuda() for a in data("val",TASK,SEED))
    rest=(real.cuda(),*(a.cuda() for a in arrays))
    for arm in ARMS:
        exclusive(info)
        torch.cuda.reset_peak_memory_stats()
        train(arm,tuple(a.cuda() for a in schedule),(tr,val,*rest,eos),info,HERE/"runs"/str(SEED))
        torch.cuda.empty_cache()
    write(HERE/"data/gpu_training_receipt.json",dict(seconds=time.monotonic()-start,
          teacher_forcing_s=teacher,gpu=info))


if __name__=="__main__":
    main()
