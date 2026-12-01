"""Train the nine fixed-budget native MatterGPT curriculum controls."""
import argparse
from collections import Counter
import math
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from constraints import Grammar
from gpu30 import GPU
from io30 import B,D,EOS,BOS,HERE,MODES,P27,SEEDS,STOI,SYSTEMS,csv_out,digest,dump,jsonl,read,rows
from kv import KVDecoder
from model24 import load_m1
from model27 import save_weight
from sample30 import decode,package

ARM_ORDER=tuple(D["B_arms"])
DEVICE="cuda:0"


class Data:
    def __init__(self):
        self.table={}
        for split in ("train","val"):
            for r in rows(P27/f"data_manifest/A_{split}.csv"):
                gid=r["Group_ID"]
                assert gid not in self.table
                self.table[gid]=(split,[STOI[w] for w in r["SLICES"].split()],
                                 float(r["Energy"]),SYSTEMS.index(r["Crystal_System"]))
        self.val=sorted((g for g in self.table if self.table[g][0]=="val"),
                        key=lambda g:len(self.table[g][1]))
        self.split={k:{g for g, v in self.table.items() if v[0]==k} for k in ("train","val")}

    def tensors(self,groups):
        dat=[self.table[g] for g in groups]
        lengths=[len(v[1])+1 for v in dat]
        width=max(lengths)
        x=[[BOS,*v[1],*([EOS]*(width-n))] for v,n in zip(dat,lengths,strict=True)]
        y=[[*(v[1]),EOS,*([EOS]*(width-n))] for v,n in zip(dat,lengths,strict=True)]
        p=[[v[2]] for v in dat]
        assert all(len(v)==width for v in x+y)
        z=torch.tensor([v[3] for v in dat],device=DEVICE)
        sys=F.one_hot(z,7).to(torch.float32)
        lengths=torch.tensor(lengths,device=DEVICE)
        active=torch.arange(width,device=DEVICE)<lengths[:,None]
        return torch.tensor(x,device=DEVICE),torch.tensor(y,device=DEVICE),torch.tensor(
            p,dtype=torch.float32,device=DEVICE),sys,lengths,active


@torch.inference_mode()
def validate(model,data,buckets):
    model.eval()
    out=[]
    for start in range(0,len(data.val),16):
        groups=data.val[start:start+16]
        x,y,p,s,n,active=data.tensors(groups)
        logits=model(x,prop=p,sym=s)[0].float()
        assert torch.isfinite(logits).all()
        logp=logits.log_softmax(dim=-1)
        nll=-logp.gather(-1,y[...,None]).squeeze(-1)
        es=n-1
        line=torch.arange(len(groups),device=DEVICE)
        probability=logp[...,EOS].exp()
        gold=y==EOS
        competitor=torch.cat((logits[...,:EOS],logits[...,EOS+1:]),dim=-1).amax(-1)
        top=logits.argmax(-1)==EOS
        cal=[]
        for i in range(10):
            keep=(probability>=i/10)&((probability<(i+1)/10) if i<9 else (probability<=1))&active
            cal.append(torch.stack((keep.sum(1),(keep*probability).sum(1),(keep*gold).sum(1)),1))
        bins=torch.stack(cal,1).cpu().tolist()
        results=torch.stack((n,(nll*active).sum(1),nll[line,es],top[line,es],
                             (logits[...,EOS]-competitor)[line,es],
                             ((probability-gold.float()).square()*active).sum(1),
                             (top&~gold&active).sum(1),
                             (1-probability[line,es]).square()),dim=1).cpu().tolist()
        for g,d,cal_bins in zip(groups,results,bins,strict=True):
            ct,loss,eos,acc,margin,brier,early,p_eos_brier=d
            out.append(dict(group=g,difficulty=buckets[g],targets=int(ct),nll_sum=loss,
                full_nll=loss/ct,eos_nll=eos,eos_top1=int(acc),eos_margin=margin,
                brier_numerator=brier,eos_positive_brier=p_eos_brier,nonterminal_eos_argmax=int(early),
                calibration=cal_bins))
    return out


def learning_rate(step):
    if step<=D["warmup"]:
        return D["learning_rate"]*step/D["warmup"]
    f=(1+math.cos(math.pi*(step-D["warmup"])/(D["updates"]-D["warmup"])))/2
    return D["floor"]+(D["learning_rate"]-D["floor"])*f


def train(seed,arm,schedule,data,buckets,gpu):
    run=B/"runs"/str(seed)/arm
    run.mkdir(parents=True)
    model,origin=load_m1("eform",seed)
    model.to(DEVICE)
    torch.manual_seed(D["training_rng"]+seed)
    torch.cuda.manual_seed(D["training_rng"]+seed)
    optimizer=model.configure_optimizers(SimpleNamespace(
        learning_rate=D["learning_rate"],betas=(.9,.95),weight_decay=.1))
    start=time.monotonic()
    dump(run/"val_000.json",validate(model,data,buckets))
    number=0
    active_wall=0.
    seen=Counter()
    full_tokens=0
    padded=0
    training=[]
    for epoch in schedule:
        for j in epoch["order"][arm]:
            if number%25==0:
                gpu.validate()
            model.train()
            groups=epoch["batches"][j]
            assert all(g in data.split["train"] for g in groups)
            x,y,p,s,n,mask=data.tensors(groups)
            count=int(mask.sum())
            optimizer.zero_grad(set_to_none=True)
            rate=learning_rate(number+1)
            for pg in optimizer.param_groups:
                pg["lr"]=rate
            torch.cuda.synchronize()
            t=time.monotonic()
            with torch.autocast("cuda",dtype=torch.bfloat16):
                logits=model(x,prop=p,sym=s)[0]
                ce=F.cross_entropy(logits.float().transpose(1,2),y,reduction="none")
                loss=(mask*ce).sum()/count
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
            optimizer.step()
            torch.cuda.synchronize()
            active_wall+=time.monotonic()-t
            number+=1
            seen.update(groups)
            full_tokens+=count
            padded+=x.numel()
            training.append(dict(update=number,epoch=epoch["epoch"],batch=j,groups=len(groups),
                targets=count,padded_tokens=x.numel(),loss=float(loss.detach()),gradient_norm=float(norm),
                lr=rate,seconds_active=active_wall))
            if number in D["validation_updates"]:
                validation=validate(model,data,buckets)
                dump(run/f"val_{number:03d}.json",validation)
                print("B TRAIN",seed,arm,number,round(np.mean([d["eos_nll"] for d in validation]),5),flush=True)
    assert set(seen)==data.split["train"] and set(seen.values())=={3}
    assert number==D["updates"] and full_tokens==sum(x["receipt"][arm]["true_tokens"] for x in schedule)
    assert padded==sum(x["receipt"][arm]["padding_tokens"] for x in schedule)
    assert all(math.isfinite(x["loss"]) and math.isfinite(x["gradient_norm"]) for x in training)
    save_weight(run/"model.pt",model)
    weight=digest(run/"model.pt")
    csv_out(run/"training.csv",training)
    receipt=dict(seed=seed,arm=arm,initial_source=origin,weight_sha=weight,updates=number,
                 exposures=sum(seen.values()),tokens=full_tokens,padded=padded,active_s=active_wall,
                 wall_s=time.monotonic()-start,precision="BF16 autocast / FP32 weights",
                 peak_allocated=torch.cuda.max_memory_allocated())
    dump(run/"train_receipt.json",receipt)
    return receipt


@torch.inference_mode()
def generate(seed,arm,gpu):
    path=B/"runs"/str(seed)/arm
    m,origin=load_m1("eform",seed)
    receipt=read(path/"train_receipt.json")
    assert digest(path/"model.pt")==receipt["weight_sha"]
    m.load_state_dict(torch.load(path/"model.pt",map_location="cpu",weights_only=True),strict=True)
    m.to(DEVICE).eval()
    g=Grammar(STOI)
    records=[]
    spent=[]
    for b in range(10):
        gpu.validate()
        # The formation-energy condition is in the original M1 physical units.
        rows_=[dict(candidate_id=i,condition={"formation_energy_per_atom":D["target"]},
                    target_system=SYSTEMS[i % len(SYSTEMS)]) for i in range(b*10,(b+1)*10)]
        block=dict(requests=rows_,rng=D["sampling_seed_B"]+seed*10+b,task="eform",train_seed=seed,id=f"{b:02d}")
        for dec in (MODES if b%2==0 else MODES[::-1]):
            torch.cuda.synchronize()
            ids,record,t=decode(KVDecoder(m),g,rows_,block["rng"],dec)
            torch.cuda.synchronize()
            unpacked=[dict(r,model_arm=arm) for r in package(block,dec,ids,record,g,receipt["weight_sha"],
                                                           f"B:{seed}:{arm}")]
            dump(path/f"raw_{dec}_{b:02d}.json",unpacked)
            records.extend(unpacked)
            spent.append(dict(seed=seed,model_arm=arm,decoder=dec,block=b,**t))
        print("B GEN",seed,arm,b,flush=True)
    assert len(records)==200
    dump(path/"raw_all.json",records)
    csv_out(path/"gpu_batches.csv",spent)


@torch.inference_mode()
def verify_native(seed):
    m,unused=load_m1("eform",seed)
    m.to(DEVICE).eval()
    from generate import decode as historical
    g=Grammar(STOI)
    conditions=[dict(candidate_id=i,condition={"formation_energy_per_atom":D["target"]},
                     target_system=SYSTEMS[i]) for i in range(2)]
    for decoder in MODES:
        left,rec=historical(m,g,conditions,D["sampling_seed_B"]-1,decoder)
        right,obs,t=decode(KVDecoder(m),g,conditions,D["sampling_seed_B"]-1,decoder)
        assert (left,rec)==(right,obs),f"{seed} {decoder} cache / policy contract"


def main(uuid):
    gpu=GPU(uuid,B/"logs/gpu_telemetry.csv")
    receipt=read(HERE/"data/difficulty_receipt.json")
    assert receipt["passed"]
    schedules=read(HERE/"data/batch_manifest.json")
    difficulty=rows(HERE/"data/eos_difficulty_oof.csv")
    data=Data()
    info=[]
    try:
        for seed in SEEDS:
            verify_native(seed)
            catalog={r["group"]:r["difficulty"] for r in difficulty if int(r["seed"])==seed and r["split"]=="val"}
            assert set(catalog)==data.split["val"]
            done=[]
            for a in ARM_ORDER:
                torch.cuda.reset_peak_memory_stats()
                done.append(train(seed,a,schedules[str(seed)],data,catalog,gpu))
            keys=("updates","exposures","tokens","padded")
            assert len({tuple(r[k] for k in keys) for r in done})==1
            assert len({r["initial_source"]["sha256"] for r in done})==1
            dump(B/"runs"/str(seed)/"budget_gate.json",dict(passed=True,arms=done))
            info.extend(done)
            if seed==SEEDS[0]:
                dump(B/"pilot_gate.json",dict(passed=True,scope="engineering/exposure only",
                                              structure_results_not_used=True))
        # Keep Test untouched and do not use generation to select a stopping time.
        for seed in SEEDS:
            for a in ARM_ORDER:
                generate(seed,a,gpu)
        dump(B/"receipt.json",dict(uuid=uuid,cuda_seconds=gpu.elapsed(),trainings=info,requests=1800))
    finally:
        gpu.finish()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("uuid")
    main(p.parse_args().uuid)
