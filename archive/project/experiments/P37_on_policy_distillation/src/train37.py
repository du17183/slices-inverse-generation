"""K4 stopped on-policy rollouts and exact-token K1/K2/K3 controls."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
for module_dir in ("repositories/SLICES-v4.0.2/src","experiments/P16_constraint_validation/src"):
    sys.path.insert(0,str(ROOT/module_dir))
import slices.core
import generate

from collections import Counter,defaultdict
import os
import sys
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from pymatgen.core import Composition
from torch.nn.utils import clip_grad_norm_

from common37 import HERE,RUN,DATA,P36,P26,PLAN,TC,VOCAB,STOI,EOS,WINDOW,dump,read,rows,digest,csv_out
from common37 import seed37,arch_state,teacher_logp,gkd,decision_batch,native
from common36 import distill
from model24 import load_m1
from constraints import Grammar
from gpu30 import GPU
from labels36 import StructIndex
from prep_dpo31 import exact_lengths
from rollout37 import rollout
from student36 import teacher_bank


class Guard(GPU):
    def validate(self):
        if self.error is not None:
            raise RuntimeError("P37 GPU resource conflict") from self.error
        if self.elapsed()+getattr(self,"prior",0)>PLAN["guard"]["seconds"]:
            raise TimeoutError("P37 single-card aggregate limit")


def fresh_arm(lock):
    model,identity=load_m1("eform",PLAN["seed"])
    assert identity["sha256"]==lock
    model.eval().cuda()
    return model


def opt_for(model):
    return torch.optim.AdamW(model.parameters(),lr=PLAN["lr"],betas=(.9,.95),
                             weight_decay=PLAN["weight_decay"],fused=True)


def opt_step(model,opt,loss):
    if not loss.isfinite():
        raise FloatingPointError("Nonfinite training loss")
    loss.backward()
    norm=clip_grad_norm_(model.parameters(),PLAN["gradient_clip"],error_if_nonfinite=True)
    opt.step()
    torch.cuda.synchronize()
    return float(norm)


def snapshot(model,path):
    temp=path.with_suffix(".partial")
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},temp)
    temp.rename(path)
    return digest(path)


def formula(ids,g):
    atoms=[]
    for u in ids:
        w=VOCAB[u]
        if w in g.elements:
            atoms.append(w)
        elif atoms:
            break
    if not atoms:
        return None
    amounts=Counter(atoms)
    z=sum(amounts.values())
    return tuple(sorted((x,round(n/z,10)) for x,n in amounts.items()))


def exclude_holdouts(traces,index,g):
    for r in traces:
        st=r["states"][-1] if r["states"] else None
        terminal=r["legal_eos"] or (
            st and r["first_violation"] is None and len(r["ids"])==WINDOW and len(r["ids"])==r["valid_length"])
        cp=formula(r["ids"],g) if terminal else None
        r["heldout_quarantine"]=bool(cp and index.nonrecon_possible_overlap(cp))
    return [r for r in traces if r["valid_length"] and not r["heldout_quarantine"]]


def batch_target(model,teacher,rr):
    clipped=[dict(r,ids=r["ids"][:r["valid_length"]]) for r in rr]
    x,y,v,p,s=decision_batch(clipped,"cuda")
    legal=torch.from_numpy(np.concatenate([r["legal"] for r in rr])).cuda()
    assert all(len(x["ids"])==len(x["legal"]) for x in clipped)
    t=time.monotonic()
    with torch.no_grad():
        zt=teacher(x,prop=p,sym=s)[0][v].float()
        q=teacher_logp(zt,legal)
    torch.cuda.synchronize()
    tf=time.monotonic()-t
    t=time.monotonic()
    zs=model(x,prop=p,sym=s)[0][v].float()
    torch.cuda.synchronize()
    sf=time.monotonic()-t
    cached=torch.from_numpy(np.concatenate([r["student_logits"] for r in rr])).cuda()
    delta=float((cached-zs.detach()).abs().max())
    if delta>2e-4:
        raise RuntimeError(f"Teacher-forced student changed its actual rollout logits: {delta}")
    return y[v],legal,q,zs,zt,delta,tf,sf


def online(guard,lock):
    out=RUN/"K4"
    out.mkdir(exist_ok=False)
    tapes=out/"tapes"
    tapes.mkdir()
    teacher=fresh_arm(lock).requires_grad_(False)
    student=fresh_arm(lock)
    model_hash=arch_state(teacher)
    assert model_hash==arch_state(student) and all(a.data_ptr()!=b.data_ptr() for a,b in zip(
        teacher.parameters(),student.parameters()))
    opt=opt_for(student)
    g=Grammar(STOI)
    pool=read(DATA/"train_conditions.json")
    reference=StructIndex()
    shuffle=random.Random(seed37("conditions"))
    stream=[]
    while len(stream)<PLAN["updates"]*PLAN["batch"]:
        p=pool.copy()
        shuffle.shuffle(p)
        stream.extend(p)
    receipts=[]
    history=[]
    t0=time.monotonic()
    cumulative=0.
    tapes_index=[]
    bs=PLAN["batch"]
    for step in range(1,PLAN["updates"]+1):
        guard.validate()
        r0=time.monotonic()
        prompts=stream[(step-1)*bs:step*bs]
        prompts=[dict(group=x["group"],system=x["system"],sample_id=f"K4:{step:03d}:{j}",target=x["target"])
                 for j,x in enumerate(prompts)]
        used_seed=seed37("online",step)
        rr, roll=rollout(student,g,prompts,used_seed,"C0",guard,truncate=True)
        keep=exclude_holdouts(rr,reference,g)
        if not keep:
            dump(out/f"failed_step_{step}.json",{"reason":"No admissible student prefix","sample_ids":[x["sample_id"] for x in rr]})
            raise ValueError("Empty online optimization batch")
        opt.zero_grad(set_to_none=True)
        sampled,legal,q,zs,zt,delta,teacher_s,student_s=batch_target(student,teacher,keep)
        td=time.monotonic()
        unit=gkd(zs,q,beta=PLAN["beta_teacher"])
        reduced=unit.mean()
        per=unit.detach().cpu().numpy()
        lp=zs.detach().log_softmax(-1)
        nll=float(-lp.gather(1,sampled[:,None]).mean())
        entropy=float(-(lp*lp.exp()).sum(-1).mean())
        l0=gkd(zs.detach(),q,beta=0)
        kl=float(l0.mean())
        ill=((~legal)*lp.exp()).sum(-1).cpu().numpy()
        z0=zs.detach().cpu().numpy()
        tt=zt.cpu().numpy()
        backward=time.monotonic()
        norm=opt_step(student,opt,reduced)
        backward_s=time.monotonic()-backward
        forward_loss_s=backward-td
        cumulative+=time.monotonic()-r0
        i=0
        episode=[]
        offsets=[0]
        for r in rr:
            dropped=r["heldout_quarantine"]
            consumed=r["valid_length"] if not dropped else 0
            mean_loss=float(per[i:i+consumed].mean()) if consumed else None
            episode.append({k:v for k,v in r.items() if k not in ("student_logits","student_sample_logp","legal","raw_illegal")}
                          | dict(n_supervised=consumed,mean_loss=mean_loss,condition_id=r["group"]))
            history.append(dict(group=r["group"],system=r["system"],target=r["target"],n=consumed))
            offsets.append(i+consumed)
            i+=consumed
        assert i==len(per)
        p=tapes/f"step_{step:03d}.npz"
        np.savez(p,teacher_logits=tt,student_logits=z0,teacher_prob=q.exp().cpu().numpy(),
                 legal=legal.cpu().numpy(),sampled_ids=sampled.cpu().numpy(),
                 student_sampling_logp=np.concatenate([r["student_sample_logp"] for r in keep]),
                 jsd=per,forward_kl=l0.cpu().numpy(),illegal_mass=ill,offsets=np.asarray(offsets,np.int32))
        meta=dict(step=step,seed=used_seed,token_count=len(per),rollouts=bs,prob_tape=str(p.relative_to(HERE)),
                  student_behavior_revision=step-1,cache_replay_max_error=delta,mean_jsd=float(reduced.detach()),
                  mean_full_fkl=kl,nll_sampled=nll,entropy=entropy,gradient_norm=norm,
                  violation=sum(r["first_violation"] is not None for r in rr),
                  eos=sum(r["legal_eos"] for r in rr),empty=sum(r["empty_at"] is not None for r in rr),
                  quarantine=len(rr)-len(keep),contexts=len(keep),rollout_s=roll["seconds"],
                  parser_s=roll["parser_seconds"],cache_forwards=roll["cache_forwards"],
                  teacher_fwd_s=teacher_s,student_fwd_s=student_s,loss_and_transfer_s=forward_loss_s,
                  backward_and_opt_s=backward_s,active_cumulative_s=cumulative,episode=episode)
        dump(tapes/f"step_{step:03d}.json",meta)
        tapes_index.append(dict(step=step,file=str(p.relative_to(HERE)),sha256=digest(p),positions=len(per)))
        receipts.append({k:v for k,v in meta.items() if k!="episode"})
        if step%20==0:
            print("K4 online",step,"total tokens",sum(r["token_count"] for r in receipts),
                  "elapsed",round(time.monotonic()-t0,1),"positions",len(per),flush=True)
    assert arch_state(teacher)==model_hash and all(p.grad is None for p in teacher.parameters())
    count=sum(r["token_count"] for r in receipts)
    keys=dict(steps=receipts,updates=len(receipts),tokens=count,rollouts=len(history),initial_sha=lock,
              final_state_sha=arch_state(student),teacher_before_after_sha=model_hash,
              active_s=cumulative,stage_wall_s=time.monotonic()-t0)
    keys["model_sha"]=snapshot(student,out/"model.pt")
    dump(out/"training.json",keys)
    csv_out(out/"probability_manifest.csv",tapes_index)
    dump(DATA/"effective_online_exposure.json",history)
    if count<PLAN["min_total_tokens"] or count/len(history)<PLAN["min_mean_prefix"]:
        raise ValueError("Insufficient on-policy prefix exposure")
    return keys


def control_schedules():
    exposure=read(DATA/"effective_online_exposure.json")
    base=native("train")
    k1={x["sample_id"]:x for x in base}
    pp=read(P36/"data/teacher_candidate_manifest.json")
    assert digest(P36/"data/teacher_candidate_manifest.json")==read(DATA/"model_and_data_lock.json")["P36_teacher_manifest_sha"]
    assert all(r["source_condition_id"] in k1 for r in pp)
    k3={r["sample_id"]:r for r in pp if r["D3"] and r["D1"]}
    k2={r["sample_id"]:r for r in k3.values() if r["D2"]}
    controls={"K1":k1,"K2":k2,"K3":k3}
    soft=teacher_bank(list(k3.values()),P36/"runs/teacher")
    scopes=(("system × integer eV",lambda r:(r["system"],int(np.floor(r["target"])))),
            ("system",lambda r:r["system"]),
            ("integer eV",lambda r:int(np.floor(r["target"]))))
    rng=random.Random(seed37("match_controls"))
    trials=[]
    for label,key in scopes:
        strata=defaultdict(list)
        for i,x in enumerate(exposure):
            strata[key(x)].append(i)
        schedules={}
        try:
            for arm,src in controls.items():
                bank=defaultdict(dict)
                for a,b in src.items():
                    bank[key(b)][a]={"target_ids":b["ids"]}
                schedule=[None]*len(exposure)
                for k,inds in strata.items():
                    if not bank[k]:
                        raise ValueError(f"{arm} empty training stratum {k}")
                    allocation=exact_lengths(bank[k],[exposure[i]["n"] for i in inds],rng)
                    for i,t in zip(inds,allocation,strict=True):
                        schedule[i]=t
                schedules[arm]=schedule
            break
        except ValueError as failure:
            trials.append(dict(stratum=label,error=str(failure)))
    else:
        dump(DATA/"matching_failure.json",{"trials":trials})
        raise ValueError("No exact-token control schedule")
    stats={}
    def metrics(t): return dict(rows=len(t),tokens=sum(r["n"] for r in t),
            systems=Counter(r["system"] for r in t),mean_eform=float(np.mean([r["target"] for r in t])),
            strata=Counter(str(key(r)) for r in t),length_quantiles=np.quantile([r["n"] for r in t],[0,.1,.25,.5,.75,.9,1]).tolist())
    stats["K4"]=metrics(exposure)
    for a,s in schedules.items():
        rec=[controls[a][q] for q in s]
        stats[a]=metrics([dict(r,n=len(r["ids"])) for r in rec])
        for fld in ("tokens","rows","strata"):
            assert stats[a][fld]==stats["K4"][fld]
    dump(DATA/"control_schedules.json",schedules)
    dump(DATA/"matching_receipt.json",dict(scheme=label,attempts=trials,stats=stats))
    return controls,schedules,soft


def control(arm,db,schedule,soft,guard,lock):
    out=RUN/arm
    out.mkdir(exist_ok=False)
    m=fresh_arm(lock)
    opt=opt_for(m)
    rec=[]
    timer=time.monotonic()
    active=0.
    teacher_label_kind="P36 cached" if arm=="K3" else "none"
    for step in range(1,PLAN["updates"]+1):
        guard.validate()
        t=time.monotonic()
        bs=PLAN["batch"]
        ids=schedule[(step-1)*bs:step*bs]
        rr=[db[k] for k in ids]
        x,y,v,p,s=decision_batch(rr,"cuda")
        opt.zero_grad(set_to_none=True)
        f0=time.monotonic()
        z=m(x,prop=p,sym=s)[0][v].float()
        torch.cuda.synchronize()
        forward=time.monotonic()-f0
        nll=F.cross_entropy(z,y[v])
        if arm=="K3":
            q=torch.cat([soft[r["sample_id"]] for r in rr],dim=0).cuda()
            loss=distill(z,q,TC).mean()
        else:
            loss=nll
        t1=time.monotonic()
        grad=opt_step(m,opt,loss)
        back=time.monotonic()-t1
        active+=time.monotonic()-t
        rec.append(dict(step=step,tokens=int(v.sum()),input_slots=y.numel(),loss=float(loss.detach()),
                        nll=float(nll.detach()),gradient_norm=grad,ids=ids,student_fwd_s=forward,
                        backward_and_opt_s=back,active_cumulative_s=active))
    h=snapshot(m,out/"model.pt")
    dump(out/"training.json",dict(initial_sha=lock,model_sha=h,active_s=active,stage_wall_s=time.monotonic()-timer,
               updates=len(rec),tokens=sum(r["tokens"] for r in rec),steps=rec,teacher_target=teacher_label_kind))
    print(arm,"finished",len(rec),sum(r["tokens"] for r in rec),"active",round(active,2),flush=True)


def main():
    gate=read(DATA/"cpu_gate.json")
    assert gate["passed"] and gate["design_sha"]==digest(HERE/"config/design.json")
    lock=read(DATA/"model_and_data_lock.json")[str(PLAN["seed"])]["sha256"]
    resource=Guard(PLAN["guard"]["uuid"],HERE/"logs/train_gpu.csv")
    try:
        before=resource.elapsed()
        resume="--resume-controls" in sys.argv[1:]
        if resume:
            recovered=read(DATA/"online_postrun_recovery.json")
            resource.prior=recovered["prior_gpu_s"]
            assert recovered["initial_sha"]==lock
            assert recovered["model_sha"]==digest(RUN/"K4/model.pt")
            assert recovered["probability_manifest_sha"]==digest(RUN/"K4/probability_manifest.csv")
            assert recovered["tokens"]==read(RUN/"K4/training.json")["tokens"]
        else:
            online(resource,lock)
        db,schedules,soft=control_schedules()
        for arm in ("K1","K2","K3"):
            control(arm,db[arm],schedules[arm],soft,resource,lock)
        jobs=[read(RUN/a/"training.json") for a in ("K1","K2","K3","K4")]
        assert len({(j["tokens"],j["updates"]) for j in jobs})==1
        resource.validate()
        dump(DATA/"train_gpu_receipt.json",dict(held_s=resource.elapsed()+getattr(resource,'prior',0),before_s=before,
                control_resume_s=resource.elapsed() if resume else None,
                prior_online_s=getattr(resource,'prior',0),peak_allocated_bytes=torch.cuda.max_memory_allocated(),uuid=resource.uuid,status="PASS"))
    except BaseException as failure:
        dump(DATA/"train_gpu_failure.json",dict(held_s=resource.elapsed(),reason=repr(failure)))
        raise
    finally:
        resource.finish()


if __name__=="__main__":
    main()
