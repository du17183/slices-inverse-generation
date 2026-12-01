"""Train and evaluate a single matched P36 student cohort after teacher data gates."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
for folder in ("repositories/SLICES-v4.0.2/src","experiments/P16_constraint_validation/src"):
    sys.path.insert(0,str(ROOT/folder))
import slices.core
import generate

import os
from collections import defaultdict
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_

from common36 import DATA,RUN,HERE,PLAN,SEED,STOI,EOS,VOCAB,WINDOW,rng_seed
from common36 import native,padded,constrained_logp,distill,digest,read,dump,csv_out
from constraints import Grammar,State
from model24 import load_m1
from sample36 import generate
from teacher36 import Resource
from syntax35 import read_records

ARMS=("K0","K1","K2","K3","K4")


def teacher_bank(data,root):
    byfile=defaultdict(list)
    for item in data:
        byfile[item["prob_file"]].append(item)
    result={}
    for file,items in byfile.items():
        path=root/file
        sha=digest(path)
        assert all(x["prob_sha"]==sha for x in items)
        with np.load(path,allow_pickle=False) as f:
            s=f["sample_id"]
            draws=f["drawn"]
            q=f["kd_logp"]
            for x in items:
                row=int(x["prob_row"])
                ids=x["ids"]
                assert x["sample_id"]==str(s[row]) and ids==draws[row,:len(ids)].tolist()
                result[x["sample_id"]]=torch.from_numpy(q[row,:len(ids)].copy())
    return result


def make_teacher_val(model,grammar,out):
    """Score saved K0/C2 prefixes separately so inference timing has no tape writes."""
    corpus=[]
    for item in read(out/"all_raw.json"):
        if item["readout_status"]!="OK" or not item["eos_prefix_legal"]:
            continue
        state=State(grammar)
        phase=[]
        for idx in item["raw_generated_ids"]:
            phase.append(state.phase)
            state.append(VOCAB[idx])
        corpus.append(dict(ids=item["raw_generated_ids"],sample_id=item["sample_id"],group=item["condition_id"],
                           target=item["condition"]["formation_energy_per_atom"],system=item["target_system"],
                           role=phase))
    return corpus,reference_probabilities(model,grammar,corpus)


def full_support_for(record,grammar):
    state=State(grammar)
    z=torch.zeros(len(record["ids"]),len(VOCAB),dtype=torch.bool)
    for t,idx in enumerate(record["ids"]):
        keep=[STOI[w] for w in state.allowed(WINDOW-t,2)]
        assert idx in keep
        z[t,keep]=True
        state.append(VOCAB[idx])
    return z


@torch.inference_mode()
def reference_probabilities(model,g,records):
    masks={r["sample_id"]:full_support_for(r,g) for r in records}
    q={}
    for i in range(0,len(records),12):
        b=records[i:i+12]
        x,y,valid,p,s=padded(b,"cuda")
        z=model(x,prop=p,sym=s)[0].float()
        for j,row in enumerate(b):
            n=len(row["ids"])
            q[row["sample_id"]]=constrained_logp(z[j,:n],masks[row["sample_id"]].to(z.device),PLAN["T_kd"]).cpu()
    return q


def real_val_teacher(model,g):
    rr=native("val")
    graph={r["group"]:r for r in read_records("val")}
    for z in rr:
        z["role"]=[f["prefix"]["phase"] for f in graph[z["group"]]["features"]]
    return rr,reference_probabilities(model,g,rr)


@torch.inference_mode()
def diag(model,records,teachers,out):
    report=[]
    posdata=defaultdict(list)
    root=out.parent
    root.mkdir(parents=True,exist_ok=True)
    for i in range(0,len(records),12):
        b=records[i:i+12]
        x,y,valid,p,s=padded(b,"cuda")
        z=model(x,prop=p,sym=s)[0].float()
        student_lp=z.log_softmax(-1)
        for j,row in enumerate(b):
            L=len(row["ids"])
            q=teachers[row["sample_id"]].to(z.device)
            eligible=q.isfinite()
            sl=student_lp[j,:L]
            sp=sl.exp()
            iv=(sp*~eligible).sum(-1)
            old=q.exp()
            clipped=constrained_logp(z[j,:L],eligible,PLAN["T_kd"])
            illegal=(~eligible).gather(1,sl.argmax(dim=-1,keepdim=True)).flatten()
            kl=distill(z[j,:L],q,PLAN["T_kd"])/PLAN["T_kd"]**2
            cast=clipped.masked_fill(~eligible,0.)
            q_legal=q.masked_fill(~eligible,0.)
            kl_legal=(old*(q_legal-cast)).sum(-1)
            full_nll=-sl.gather(1,y[j,:L,None]).flatten()
            correct=sl.argmax(-1)==y[j,:L]
            if not torch.isfinite(kl).all() or not torch.isfinite(iv).all():
                raise FloatingPointError("invalid diagnostic")
            ll=L-1
            scalars=dict(p_illegal=float(iv.sum()),kl=float(kl.sum()),kl_c2=float(kl_legal.sum()),
                         nll=float(full_nll.sum()),correct=int(correct.sum()),illegal_argmax=int(illegal.sum()),
                         eos_nll=float(full_nll[ll]),eos_correct=int(correct[ll]),tokens=L,
                         sum_illegal_eos=float(sp[:-1,EOS][~eligible[:-1,EOS]].sum()),
                         eos_den_neg=int((~eligible[:-1,EOS]).sum()))
            report.append(dict(group=row["group"],sample_id=row["sample_id"],**scalars))
            for field,val in (("illegal_prob",iv),("kl",kl),("kl_legal",kl_legal),("nll",full_nll),
                              ("correct",correct),("illegal_argmax",illegal),("C2_support",eligible.sum(-1))):
                posdata[field].append(val.detach().cpu().numpy())
            if model.head.weight.device.type == "cuda":
                posdata["teacher_prob"].append(old.cpu().numpy())
                posdata["student_C0_prob"].append(sp.cpu().numpy())
                posdata["student_C2_prob"].append(clipped.exp().cpu().numpy())
            posdata["phase"].append(np.array(row["role"]))
            posdata["y"].append(np.array(row["ids"]))
            posdata["group"].append(np.array([row["group"]]*L))
            posdata["sample_id"].append(np.array([row["sample_id"]]*L))
            posdata["position"].append(np.arange(L))
    assert len(report)==len(records)
    np.savez_compressed(out.with_suffix(".npz"),**{k:np.concatenate(v) for k,v in posdata.items()})
    dump(out.with_suffix(".json"),report)
    return dict(tokens=sum(r["tokens"] for r in report),
                nll=sum(r["nll"] for r in report)/sum(r["tokens"] for r in report),
                illegal=sum(r["p_illegal"] for r in report)/sum(r["tokens"] for r in report))


def train_arm(arm,schedule,records,soft,guard):
    out=RUN/"pilot"/arm
    out.mkdir(exist_ok=False)
    model,id0=load_m1("eform",SEED)
    Identity=read(DATA/"identities.json")[str(SEED)]
    assert id0["sha256"]==Identity["sha256"]
    model.train().cuda()
    torch.manual_seed(rng_seed("training"))
    opt=torch.optim.AdamW(model.parameters(),lr=PLAN["lr"],betas=(.9,.95),weight_decay=PLAN["weight_decay"],fused=True)
    metrics=[]
    receipts={}
    active=0.
    bs=PLAN["batch_size"]
    step_count=PLAN["updates"]
    for step in range(1,step_count+1):
        if step%5==1:
            guard.validate()
        begin=time.monotonic()
        ids=schedule[(step-1)*bs:step*bs]
        chunk=[records[k] for k in ids]
        x,y,valid,p,system=padded(chunk,"cuda")
        opt.zero_grad(set_to_none=True)
        z=model(x,prop=p,sym=system)[0].float()
        if arm=="K4":
            teacher_lp=torch.full_like(z,-torch.inf)
            teacher_lp[:,:,EOS]=0.
            for i,r in enumerate(chunk):
                n=len(r["ids"])
                teacher_lp[i,:n]=soft[r["sample_id"]].to(z.device)
            per=distill(z,teacher_lp,PLAN["T_kd"])
        else:
            per=F.cross_entropy(z.flatten(0,1),y.flatten(),reduction="none").view_as(y)
        loss=per[valid].mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        loss.backward()
        grad=clip_grad_norm_(model.parameters(),PLAN["gradient_clip"],error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize()
        active+=time.monotonic()-begin
        metrics.append(dict(step=step,sample_ids=ids,tokens=int(valid.sum()),allocated_input_slots=y.numel(),
            units=int(valid.sum()),loss=float(loss.detach()),gradient_norm=float(grad.detach()),active_train_s=active))
        if step in PLAN["token_budget_checkpoints"]:
            path=out/f"step_{step:03d}.pt"
            tmp=path.with_suffix(".partial")
            torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},tmp)
            tmp.rename(path)
            receipts[str(step)]=dict(train_s=active,tokens=sum(x["tokens"] for x in metrics),
                 sha=digest(path),path=str(path.relative_to(HERE)))
            print("Train",arm,step,"active seconds",round(active,3),flush=True)
    dump(out/"training.json",dict(steps=metrics,snapshots=receipts,active_train_s=active,
         training_seed=SEED,train_rng=rng_seed("training"),updates=step_count,initial=id0["sha256"],
         tokens=sum(r["tokens"] for r in metrics),allocated_input_slots=sum(r["allocated_input_slots"] for r in metrics)))
    del model
    return dict(active_train_s=active,snapshots=receipts)


def equal_hours(info):
    limit=min(r["active_train_s"] for r in info.values())
    results={}
    for arm,r in info.items():
        allowed={step:d for step,d in r["snapshots"].items() if d["train_s"]<=limit}
        if not allowed:
            results[arm]=None
            continue
        step=max(allowed,key=int)
        item=allowed[step].copy()
        item.update(step=int(step),gap_fraction=(limit-item["train_s"])/limit)
        results[arm]=item
    passed=all(r is not None and r["gap_fraction"]<=PLAN["matched_hours_tolerance"] for r in results.values())
    dump(DATA/"equal_hours_receipt.json",dict(active_limit_s=limit,passed=passed,chosen=results,
         tolerance=PLAN["matched_hours_tolerance"],costs_included="forward, backward, update, transfer and per-step guard; excludes snapshot storage, validation and teacher"))
    return results if passed else None


def eval_candidate(arm,weight,endpoint,req,g,pref_real,pref_c2,guard):
    guard.validate()
    m,i=load_m1("eform",SEED)
    if weight:
        ckpt=HERE/weight["path"]
        assert digest(ckpt)==weight["sha"]
        m.load_state_dict(torch.load(ckpt,map_location="cpu",weights_only=True),strict=True)
        h=weight["sha"]
    else:
        h=i["sha256"]
    m.eval().requires_grad_(False).cuda()
    out=RUN/"pilot"/arm/endpoint
    for mode in ("C0","C2"):
        generate(m,g,req,mode,out/mode,arm+":"+endpoint+":"+mode,h,guard,
                 teacher_tape=False)
    if arm=="K0":
        pref_real=real_val_teacher(m,g)
        pref_c2=make_teacher_val(m,g,out/"C2")
    a=diag(m,*pref_real,out/"real_prefix_diagnostic")
    b=diag(m,*pref_c2,out/"teacher_prefix_diagnostic")
    dump(out/"diag_receipt.json",dict(real=a,teacher=b,identity=h))
    print(arm,endpoint,"validation",a,b,flush=True)
    del m
    return pref_real,pref_c2


def main():
    assert read(DATA/"teacher_distribution_receipt.json")["passed"]
    ident=read(DATA/"training_schedule_lock.json")
    for file,key in (("teacher_candidate_manifest.json","source_sha"),("schedules.json","schedule_sha")):
        assert digest(DATA/file)==ident[key]
    raw=read(DATA/"teacher_candidate_manifest.json")
    good=[r for r in raw if r["D1"]]
    soft=teacher_bank(good,RUN/"teacher")
    assert len(good)==len(soft)
    native_records={r["sample_id"]:r for r in native("train")}
    sid_records={r["sample_id"]:dict(**r,group=r["source_condition_id"]) for r in good}
    schedules=read(DATA/"schedules.json")
    assert schedules["K3"]==schedules["K4"]
    req=read(DATA/"validation_requests.json")
    g=Grammar(STOI)
    device=read(HERE/"config/gpu_device.json")["uuid"]
    guard=Resource(device,HERE/"logs/student_gpu.csv")
    guard.earlier=read(DATA/"teacher_gpu_receipt.json")["held_s"]
    try:
        (RUN/"pilot").mkdir(exist_ok=False)
        pre,routes=eval_candidate("K0",None,"fixed",req,g,None,None,guard)
        training={}
        for arm in ARMS[1:]:
            training[arm]=train_arm(arm,schedules[arm],native_records if arm=="K1" else sid_records,soft,guard)
        outcomes={a:read(RUN/"pilot"/a/"training.json") for a in ARMS[1:]}
        assert len({(r["updates"],r["tokens"]) for r in outcomes.values()})==1
        steps=equal_hours(training)
        for a,x in outcomes.items():
            eval_candidate(a,x["snapshots"][str(PLAN["updates"])],"fixed",req,g,pre,routes,guard)
            if steps and steps[a]["step"]!=PLAN["updates"]:
                eval_candidate(a,steps[a],"matched",req,g,pre,routes,guard)
        guard.validate()
        dump(DATA/"student_gpu_receipt.json",dict(uuid=guard.uuid,held_s=guard.elapsed(),
            total_with_teacher_s=guard.elapsed()+guard.earlier,torch_version=str(torch.__version__),
            peak_cuda_bytes=torch.cuda.max_memory_allocated(),status="PASS"))
    except BaseException as e:
        dump(DATA/"student_gpu_failure.json",dict(reason=repr(e),held_s=guard.elapsed(),
                   total_with_teacher_s=guard.elapsed()+guard.earlier,uuid=guard.uuid))
        raise
    finally:
        guard.finish()


if __name__=="__main__":
    main()
