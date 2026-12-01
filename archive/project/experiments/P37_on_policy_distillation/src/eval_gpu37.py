"""Evaluate 128 paired fresh prompts per arm and decoder and save on-trajectory diagnostics."""
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch

from train37 import Guard,fresh_arm
from common37 import HERE,DATA,RUN,PLAN,STOI,EOS,WINDOW,VOCAB
from common37 import read,dump,digest,seed37,decision_batch,gkd,teacher_logp,arch_state
from constraints import Grammar
from rollout37 import rollout
from sample30 import package

ARMS=("K0","K1","K2","K3","K4")


@torch.inference_mode()
def teacher_score(teacher,rr):
    qrows=[dict(r,ids=r["ids"][:r["valid_length"]]) for r in rr if r["valid_length"]]
    start=time.monotonic()
    if not qrows:
        raise ValueError("Ended cohort has no valid prefix positions")
    x,y,v,p,s=decision_batch(qrows,"cuda")
    zt=teacher(x,prop=p,sym=s)[0][v].float()
    z=torch.from_numpy(np.concatenate([r["student_logits"] for r in qrows])).cuda()
    let=torch.from_numpy(np.concatenate([r["legal"] for r in qrows])).cuda()
    q=teacher_logp(zt,let)
    p=z.softmax(-1)
    js=gkd(z,q,beta=PLAN["beta_teacher"])
    fkl=gkd(z,q,beta=0.)
    ill=(p*~let).sum(-1)
    torch.cuda.synchronize()
    files=dict(teacher_logits=zt.cpu().numpy(),student_logits=z.cpu().numpy(),legal=let.cpu().numpy(),
               q=q.exp().cpu().numpy(),jsd=js.cpu().numpy(),fkl=fkl.cpu().numpy(),illegal=ill.cpu().numpy(),
               sampled_ids=y[v].cpu().numpy())
    assert all(np.isfinite(x).all() for k,x in files.items() if k not in ("legal","sampled_ids"))
    return files,time.monotonic()-start


def verify_training_inputs():
    debt=read(DATA/"train_gpu_receipt.json")
    tokens=set()
    for a in ("K1","K2","K3","K4"):
        r=read(RUN/a/"training.json")
        assert r["model_sha"]==digest(RUN/a/"model.pt") and r["updates"]==PLAN["updates"]
        tokens.add(r["tokens"])
    assert len(tokens)==1
    return debt


def generate_eval(teacher,student,roster,g,resource,arm,mode,weight):
    root=RUN/"evaluation"/arm/mode
    root.mkdir(parents=True)
    began=time.monotonic()
    rows,perf=[],[]
    for i in range(0,len(roster),PLAN["eval_batch"]):
        resource.validate()
        original=roster[i:i+PLAN["eval_batch"]]
        seed=seed37("paired_eval",i)
        req=[]
        for r in original:
            req.append(dict(sample_id=r["sample_id"],group=r["condition_id"],
                         target=r["condition"]["formation_energy_per_atom"],system=r["target_system"]))
        traces,clock=rollout(student,g,req,seed,mode,resource,truncate=False)
        dist,dist_cost=teacher_score(teacher,traces)
        packed,logs=[],[]
        for rr in traces:
            seq=rr["ids"]
            packed.append(seq+[EOS]*(WINDOW-len(seq)))
            logs.append(dict(dead_step=None,changed_top_choice=0,
                             eos_rejected_steps=[],masked_steps=rr["valid_length"] if mode=="C2" else 0,
                             n_nodes=None,covered=None))
        case=dict(id=f"eval_{i:03d}",rng=seed,task="eform",train_seed=PLAN["seed"],requests=original)
        out=list(package(case,mode,packed,logs,g,weight,f"p37:{arm}"))
        start=0
        for before,rec,r in zip(original,out,traces,strict=True):
            n=r["valid_length"]
            assert np.array_equal(dist["sampled_ids"][start:start+n],r["ids"][:n])
            rec.update(condition_id=before["condition_id"],request_id=before["sample_id"],
                raw_generated_ids=r["ids"],prefix_states=r["states"],first_violation=r["first_violation"],
                empty_at=r["empty_at"],teacher_positions=n,tape=f"prob_{i:03d}.npz",offset=start,
                all_eos=bool(r["ids"] and r["ids"][-1]==EOS))
            start+=n
        assert start==len(dist["jsd"])
        fn=root/f"prob_{i:03d}.npz"
        np.savez_compressed(fn,**dist,positions=np.array([r["valid_length"] for r in traces],dtype=np.int32))
        h=digest(fn)
        for r in out:
            r["tape_sha"]=h
        dump(root/f"raw_{i:03d}.json",out)
        clock.update(teacher_inference_s=dist_cost,
                     batch_start=i,sampling_seed=seed,first_token_count=sum(len(u["ids"]) for u in traces))
        perf.append(clock)
        rows.extend(out)
    assert len(rows)==PLAN["eval_groups"]*PLAN["eval_repeat"]
    dump(root/"raw.json",rows)
    dump(root/"generation.json",dict(rows=len(rows),began_monotonic=began,ready_monotonic=time.monotonic(),
                                      batch_clock=perf,decode_s=sum(x["seconds"] for x in perf),
                                      teacher_diag_s=sum(x["teacher_inference_s"] for x in perf),
                                      parser_s=sum(x["parser_seconds"] for x in perf)))


def main():
    debt=verify_training_inputs()
    g=Grammar(STOI)
    roster=read(DATA/"eval_requests.json")
    identity=read(DATA/"model_and_data_lock.json")[str(PLAN["seed"])]["sha256"]
    resource=Guard(PLAN["guard"]["uuid"],HERE/"logs/eval_gpu.csv")
    resource.prior=debt["held_s"]
    try:
        (RUN/"evaluation").mkdir(exist_ok=False)
        teacher=fresh_arm(identity).requires_grad_(False)
        teacher_sha=arch_state(teacher)
        assert teacher_sha==read(RUN/"K4/training.json")["teacher_before_after_sha"]
        for a in ARMS:
            m=fresh_arm(identity)
            if a=="K0":
                w=identity
            else:
                ckpt=RUN/a/"model.pt"
                w=digest(ckpt)
                m.load_state_dict(torch.load(ckpt,weights_only=True,map_location="cpu"),strict=True)
            m.eval().requires_grad_(False)
            for mode in ("C0","C2"):
                generate_eval(teacher,m,roster,g,resource,a,mode,w)
                print("P37 evaluation",a,mode,"complete",flush=True)
            del m
        assert arch_state(teacher)==teacher_sha
        resource.validate()
        dump(DATA/"eval_gpu_receipt.json",dict(held_s=resource.elapsed(),combined_gpu_s=resource.elapsed()+resource.prior,
                     status="PASS",uuid=resource.uuid,peak_bytes=torch.cuda.max_memory_allocated()))
    except BaseException as failure:
        dump(DATA/"eval_gpu_failure.json",dict(reason=repr(failure),held_s=resource.elapsed(),prior=resource.prior))
        raise
    finally:
        resource.finish()


if __name__=="__main__":
    main()
