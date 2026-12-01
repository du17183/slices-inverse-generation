"""Single-seed online rollout GRPO with equal-update and equal-target-token controls."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
for folder in ("repositories/SLICES-v4.0.2/src","experiments/P16_constraint_validation/src"):
    sys.path.insert(0,str(ROOT/folder))
import slices.core
import generate

import argparse
from collections import Counter,defaultdict
import random
import time
import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_

from archive34 import Reference,load_struct
from constraints import Grammar
from gen34 import generated
from gpu30 import GPU
from grpo_math34 import loss,standardized,token_lps
from io34 import HERE,DATA,P27,PLAN,B,EOS,WINDOW,STOI,SYSTEMS,read,rows,dump,digest,rngseed,csv_out
from model24 import load_m1,optimizer
from pipeline30 import Pipeline,choose_cpus
from prep_dpo31 import exact_lengths
from rewards34 import condition_bank
from map_pilot34 import requests


def native(part):
    return {r["Group_ID"]:dict(ids=[*[STOI[w] for w in r["SLICES"].split()],EOS],
          target=float(r["Energy"]),system=r["Crystal_System"],sample_id=r["Group_ID"])
          for r in rows(P27/"data_manifest"/f"A_{part}.csv")}


def save_weights(model,out):
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    temp=out.with_suffix(".partial")
    torch.save(model.state_dict(),temp)
    temp.replace(out)
    return digest(out)

class Admissibility:
    def __init__(self):
        self.ref=Reference()
        self.seen=defaultdict(list)
        self.exact=set()

    def __call__(self,r):
        seq=tuple(r["token_ids"][:r["first_eos"]+1] if r["first_eos"] is not None else r["token_ids"])
        body=r["slices"]
        if seq in self.exact or body in self.ref.held_sequences:
            return None,"EXACT_DUPLICATE_OR_RESERVED"
        if r["full_reconstruction"]:
            obj=load_struct(r)
            key=obj.composition.reduced_formula
            if self.ref.compare(obj,"val") or self.ref.compare(obj,"test"):
                return None,"HELDOUT_GEOMETRY"
            if any(self.ref.fit(obj,p) for p in self.seen[key]):
                return None,"GEOMETRY_DUPLICATE"
            self.seen[key].append(obj)
        elif self.ref.reserved_composition(body):
            return None,"HELDOUT_FORMULA_WITHOUT_ENDPOINT"
        if r["status"]=="RECONSTRUCTION_FAIL" and "Timeout" in str(r.get("error","")):
            return None,"INFRASTRUCTURE_TIMEOUT"
        self.exact.add(seq)
        assert all(np.isfinite(r["old_token_logp"])) and len(seq)==len(r["old_token_logp"])
        return dict(ids=seq,target=r["condition"]["formation_energy_per_atom"],system=r["target_system"],
         sample_id=r["sample_id"],group=r["condition_id"],old=r["old_token_logp"],reward=int(r["reasonable"]),
         source_reason=r["status"]),None


@torch.no_grad()
def evaluate_nll(model,validation):
    model.eval()
    nll=0.
    n=0
    for i in range(0,len(validation),16):
        t,m,_=token_lps(model,validation[i:i+16],"cuda",1.)
        nll-=float((t*m).sum())
        n+=int(m.sum())
    return nll/n

def fresh_rollout(m,reference,g,p,gpu,ident,base,rd,prompts,keep):
    folder=base/"rollouts"/f"round{rd:02d}"
    mixed=[]
    allgroups=[]
    measures=[]
    for j,cond in enumerate(prompts):
        gpu.validate()
        roster=requests(cond,B["train_group"],j*B["train_group"])
        seed=rngseed("rollout_online",rd,j)
        measures.append(generated(m,g,p,folder/f"g{j:03d}",roster,seed,"C0",ident,
                                 f"onpolicy:{rd}:{j}",trunc=False,logps=True))
    by=defaultdict(list)
    for row in p.drain():
        by[row["condition_id"]].append(row)
    assert len(by)==len(prompts)
    for j,cond in enumerate(prompts):
        t=measures[j]
        full=sorted(by[cond["condition_id"]],key=lambda r:r["candidate_id"])
        assert len(full)==B["train_group"]
        x=[]
        excluded=[]
        for r in full:
            p34,cause=keep(r)
            if p34 is not None:
                x.append(p34)
            else:
                excluded.append(dict(sample_id=r["sample_id"],cause=cause))
        allgroups.append(dict(group=cond["condition_id"],condition=cond,timing=t,eligible=len(x),
                       original_rewards=[int(r["reasonable"]) for r in full],
                       retained_rewards=[r["reward"] for r in x],exclusions=excluded,
                       outcomes=full))
        if len(x)>=2:
            with torch.no_grad():
                check,mask,_=token_lps(m,x,"cuda",B["temperature"])
                ref,_,_=token_lps(reference,x,"cuda",B["temperature"])
            maxerr=0.
            for a,row,refrow,n in zip(x,check.tolist(),ref.tolist(),mask.sum(-1).tolist(),strict=True):
                maxerr=max(maxerr,float(np.max(np.abs(np.asarray(row[:n])-a["old"]))))
                a["ref"]=refrow[:n]
            if maxerr>0.0002:
                raise RuntimeError(f"Old rollout policy replay failed by {maxerr}")
            allgroups[-1]["lp_max_err"]=maxerr
            mixed.append(x)
    dump(folder/"all_groups.json",allgroups)
    dump(folder/"admitted_probability_tape.json",mixed)
    count=sum(0<sum(r["reward"] for r in x)<len(x) for x in mixed)
    if rd==0 and count/len(prompts)<B["mixed_min"]:
        raise RuntimeError(f"Full-support on-policy reward gate FAIL: {count}/{len(prompts)}")
    if not mixed or count==0:
        raise RuntimeError("No relative reward signal")
    return mixed,allgroups


def apply_grpo(model,optimizer,groups,step,rd):
    rec=sum(groups,[])
    sizes=list(map(len,groups))
    advantage=torch.cat([standardized(torch.tensor([x["reward"] for x in z],dtype=torch.float32,device="cuda")) for z in groups])
    model.eval()
    optimizer.zero_grad(set_to_none=True)
    cur,mask,ent=token_lps(model,rec,"cuda",B["temperature"],True)
    width=cur.shape[-1]
    mats=[torch.tensor([r[k]+[0.]*(width-len(r[k])) for r in rec],device="cuda") for k in ("old","ref")]
    f,kl,clip=loss(cur,*mats,mask,advantage,sizes)
    if not torch.isfinite(f) or float(kl.detach())>B["max_sample_kl"]:
        raise FloatingPointError("GRPO policy/KL guard failed")
    f.backward()
    grad=clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    optimizer.step()
    return dict(step=step,round=rd,loss=float(f.detach()),kl=float(kl.detach()),entropy=float(ent.detach()),
                clipped=float(clip.detach()),norm=float(grad),avg_reward=float(np.mean([r["reward"] for r in rec])),
                rows=len(rec),tokens=int(mask.sum()),ids=[r["sample_id"] for r in rec],
                active_lengths=mask.sum(-1).tolist(),advantages=advantage.tolist())


def opt_for(m):
    p=optimizer(m)
    for group in p.param_groups:
        group["lr"]=B["lr"]
    return p

def simple_training(arm,m,db,schedule,valid,start_nll,base,gpu):
    opt=opt_for(m)
    out=[]
    start=time.monotonic()
    m.eval()
    for nd,ids in enumerate(schedule,1):
        gpu.validate()
        rr=[db[i] for i in ids]
        opt.zero_grad(set_to_none=True)
        token,mask,_=token_lps(m,rr,"cuda",1.)
        cost=-(token*mask).sum()/mask.sum()
        if not torch.isfinite(cost):
            raise FloatingPointError("Supervised control loss is nonfinite")
        cost.backward()
        grad=clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        out.append(dict(step=nd,nll=float(cost.detach()),rows=len(rr),tokens=int(mask.sum()),grad=float(grad),ids=ids))
    final=evaluate_nll(m,valid)
    took=time.monotonic()-start
    dir=base/arm
    dir.mkdir()
    identity=save_weights(m,dir/"model.pt")
    dump(dir/"training.json",dict(steps=out,updates=len(out),tokens=sum(r["tokens"] for r in out),
          rows=sum(r["rows"] for r in out),gpu_training_s=took,baseline_val_nll=start_nll,final_val_nll=final,
          parameters_sha=identity))
    if final-start_nll>B["nll_guard"]:
        raise RuntimeError(f"{arm} validation generalization guard failed")
    return identity

def matched_schedules(batches,bank,reference):
    r=random.Random(rngseed("match_full_sequence"))
    negatives=[v for ids in batches for v in ids if not bank[v]["reward"]]
    positive={i:dict(v,target_ids=v["ids"]) for i,v in bank.items() if v["reward"]}
    native_bank={i:dict(v,target_ids=v["ids"]) for i,v in reference.items()}
    substitutes=iter(exact_lengths(positive,[len(bank[q]["ids"]) for q in negatives],r))
    supervised=iter(exact_lengths(native_bank,[len(bank[q]["ids"]) for ids in batches for q in ids],r))
    out={"R3":batches,"R2":[[v if bank[v]["reward"] else next(substitutes) for v in ids] for ids in batches],
         "R1":[[next(supervised) for _ in ids] for ids in batches]}
    norms={}
    for arm,seq in out.items():
        db=reference if arm=="R1" else bank
        flat=sum(seq,[])
        norms[arm]=dict(updates=len(seq),rows=len(flat),tokens=sum(len(db[q]["ids"]) for q in flat),
                        positive_exposures=sum(bool(db[q].get("reward",0)) for q in flat))
    assert len({(r["updates"],r["rows"],r["tokens"]) for r in norms.values()})==1
    return out,norms

def generate_test(m,g,p,gpu,base,arm,h):
    folder=base/arm/"evaluation"
    folder.mkdir(parents=True)
    metrics=[]
    for mode in ("C0","C2"):
        start=time.monotonic()
        for j in range(0,B["eval_per_decoder"],20):
            gpu.validate()
            rr=[dict(candidate_id=i,target_system=SYSTEMS[i%7],condition={"formation_energy_per_atom":-1.0})
                for i in range(j,j+20)]
            k=j//20
            t=generated(m,g,p,folder/f"{mode}_{k}",rr,rngseed("test",k),mode,h,f"p34:{arm}:{mode}:{k}")
            metrics.append(dict(decoder=mode,**t))
        full=p.drain()
        assert len(full)==B["eval_per_decoder"]
        pipeline_wall=time.monotonic()-start
        dump(folder/f"{mode}_outcomes.json",full)
        dump(folder/f"{mode}_clock.json",dict(generation_and_reconstruction_wall_s=pipeline_wall, requests=len(full)))
    csv_out(folder/"batch_metrics.csv",metrics)

def run(uuid):
    assert read(DATA/"grpo_math_cpu.json")["passed"]
    assert (B["temperature"],B["rollout_top_k"],B["rollout_top_p"])==(.9,0,0)
    gate=read(DATA/"fresh_reward_gate.json")
    assert gate["passed"] and gate["selected"]=="C0"
    gpu=GPU(uuid,HERE/"logs/grpo_gpu.csv")
    base=HERE/"runs/grpo"
    base.mkdir(exist_ok=False)
    workers=PLAN["gpu"]["workers"]
    p=None
    try:
        p=Pipeline(HERE/"runtime/grpo",workers,PLAN["gpu"]["cpu_queue"],choose_cpus(0,workers))
        m,id0=load_m1("eform",PLAN["model_seed"])
        assert id0==gate["weights"]
        m.eval().cuda()
        ref=load_m1("eform",PLAN["model_seed"])[0].eval().cuda()
        ref.requires_grad_(False)
        g=Grammar(STOI)
        val=list(native("val").values())
        start_nll=evaluate_nll(m,val)
        t0=gpu.elapsed()
        opt=opt_for(m)
        keep=Admissibility()
        prompt=condition_bank()[B["audit_groups"]:]
        all_steps=[]
        tapes={}
        round_meta=[]
        psha=id0["sha256"]
        r3=base/"R3"
        r3.mkdir()
        for rd in range(B["rollout_rounds"]):
            t=gpu.elapsed()
            nn=B["groups_each_round"]
            lots,meta=fresh_rollout(m,ref,g,p,gpu,psha,base,rd,prompt[rd*nn:(rd+1)*nn],keep)
            rollout_wall=gpu.elapsed()-t
            for x in lots:
                for r in x:
                    tapes[r["sample_id"]]=r
            training_start=gpu.elapsed()
            tp=[]
            for epoch in range(B["reuse_epochs"]):
                for k in range(0,len(lots),B["groups_per_update"]):
                    gpu.validate()
                    z=apply_grpo(m,opt,lots[k:k+B["groups_per_update"]],len(all_steps)+1,rd)
                    all_steps.append(z)
                    tp.append(z)
            v=evaluate_nll(m,val)
            ts=gpu.elapsed()-training_start
            psha=save_weights(m,r3/f"round{rd:02d}_policy.pt")
            rr=dict(round=rd,rollout_wall_s=rollout_wall,training_and_val_s=ts,raw_requests=nn*B["train_group"],
                    mean_reward=float(np.mean([a for r in meta for a in r["original_rewards"]])),
                    variance_groups=sum(0<sum(a["reward"] for a in x)<len(x) for x in lots),
                    unique_transitions=len(tapes),validation_nll=v,sha256=psha)
            dump(r3/f"round{rd:02d}.json",dict(**rr,updates=tp))
            round_meta.append(rr)
            print("GRPO",rd,rr,flush=True)
            if v-start_nll>B["nll_guard"]:
                raise RuntimeError("GRPO held-out NLL guard failed")
        rpath=r3/"model.pt"
        rpath.hardlink_to(r3/f"round{B['rollout_rounds']-1:02d}_policy.pt")
        assert digest(rpath)==psha
        schedules,norms=matched_schedules([r["ids"] for r in all_steps],tapes,native("train"))
        dump(base/"matched_budget.json",dict(schedules=schedules,totals=norms))
        dump(r3/"training.json",dict(steps=all_steps,rounds=round_meta,num_updates=len(all_steps),
             gpu_pipeline_s=gpu.elapsed()-t0,weights=psha,baseline_val_nll=start_nll,totals=norms["R3"]))
        del m,opt
        identities={"R0":id0["sha256"],"R3":psha}
        bank=native("train")
        for arm in ("R1","R2"):
            model,identity=load_m1("eform",PLAN["model_seed"])
            assert identity==id0
            model.cuda()
            identities[arm]=simple_training(arm,model,bank if arm=="R1" else tapes,schedules[arm],val,start_nll,base,gpu)
            del model
        del ref
        for arm,h in identities.items():
            (base/arm).mkdir(exist_ok=True)
            model=load_m1("eform",PLAN["model_seed"])[0]
            if arm!="R0":
                f=base/arm/"model.pt"
                assert digest(f)==h
                model.load_state_dict(torch.load(f,map_location="cpu",weights_only=True),strict=True)
            model.eval().cuda()
            generate_test(model,g,p,gpu,base,arm,h)
            print("GRPO evaluation",arm,"complete",flush=True)
            del model
        gpu.validate()
        dump(DATA/"grpo_pilot_receipt.json",dict(uuid=uuid,held_s=gpu.elapsed(),cold_s=p.warm_seconds,truth=identities,
             seed=PLAN["model_seed"],completed=True))
    finally:
        if p is not None:
            p.close()
        gpu.finish()

if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("uuid")
    run(a.parse_args().uuid)
