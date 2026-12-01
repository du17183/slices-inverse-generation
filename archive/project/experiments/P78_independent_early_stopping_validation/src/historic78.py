"""Recover synchronized and held training measurements without linear extrapolation."""
from collections import Counter
from pathlib import Path

import numpy as np

from common78 import ARMS,OLD,OUT,STEPS,asset_id,dump,read
from data45 import get,START_SHA,STOI
from trainx import SCHEDULE,DESIGN


def lines(p):
    import json
    return [json.loads(r) for r in p.read_text().splitlines()]


def measured():
    assert len(STOI)==183
    train=get("A_train")
    schedule=np.load(SCHEDULE,allow_pickle=False)
    assert schedule.shape==(2000,DESIGN["train_batch"])
    lengths=np.array([len(r["ids"]) for r in train])
    observations=lines(OLD/"logs/gpu_observations.jsonl")
    obs={q["event"]:q for q in observations if "pid" in q}
    master=lines(OLD/"logs/gpu_budget.jsonl")
    old_start=next(q["wall_start"] for q in master if q["event"]=="start" and q["cmd"][-1]=="formal")
    old_end=next(q["wall_end"] for q in master if q["event"]=="end" and q["status"]==-15)
    boot2=next(q["wall_start"] for q in lines(OLD/"logs/gpu_lease_local.jsonl") if q["event"]=="start" and q["activity"]=="train")
    early_a1_end=obs["A1:2000"]["time"]
    more={}
    for a,f in (("A3","remote5"),("A4","remote6")):
        more[a]=next(q["wall_start"] for q in lines(OLD/f"logs/gpu_lease_{f}.jsonl") if q["event"]=="start")
    data={}
    for a in ARMS:
        folder=OLD/"training"/a
        work=lines(folder/"updates.jsonl")
        keys=[int(q["step"]) for q in work]
        dedup={q["step"]:q for q in work}
        assert sorted(dedup)==list(range(1,2001))
        repeat=len(keys)-len(dedup)
        end=read(folder/"done.json")
        for step in STEPS:
            r=lengths[schedule[:step].ravel()]
            exposure=int(len(r))
            nt=int((r-1).sum())
            q=dedup.get(step,{})
            clock=q.get("cumulative_event_s",0)
            assert abs(clock-sum(dedup[i]["gpu_event_s"] for i in range(1,step+1)))<1e-4
            assert nt==sum(dedup[i]["tokens"] for i in range(1,step+1))
            normalized=read(folder/f"validation_{step}.json")
            subtype="shared lease to observed saved-step receipt"
            extra=0
            if a=="A2" and step:
                subtype="upper allocation includes A1 handover and uncommitted/replayed work for later checkpoints"
                if step==250:
                    held=obs[f"{a}:{step}"]["time"]-early_a1_end
                else:
                    held=(old_end-early_a1_end)+(obs[f"{a}:{step}"]["time"]-boot2)
                    extra=repeat
            else:
                begin=more[a] if a in more else old_start
                held=obs[f"{a}:{step}"]["time"]-begin if step else 0.
            assert held>=clock
            samples=[]
            for name,o in obs.items():
                if not name.startswith(a+":") or int(name.split(":")[1])>step:
                    continue
                for line in o["compute"]:
                    _,pid,gib=line.split(",")
                    if int(pid)==o["pid"]:
                        samples.append(float(gib.strip().split()[0]))
            grade=dict(model_arch={"A1":"P46 M1 native","A2":"P46 M3 K=2 parallel","A3":"P76 BSP","A4":"P76 BSP permuted"}[a],
                source_sha=START_SHA,checkpoint_sha=asset_id(a,step),step=step,training_seed=45042,tokenizer_n=len(STOI),
                exposures=exposure,generation_tokens=nt,updates=step,
                auxiliary_examples=int((r<=415).sum()) if a in ("A3","A4") else exposure if a=="A2" else 0,
                auxiliary_labels=(int((r<=415).sum()) if a in ("A3","A4") else int((r-2).clip(0).sum()) if a=="A2" else 0),
                training_backbone_forward=step*(2 if a in ("A3","A4") else 1),
                training_extra_block_forward=step if a=="A2" else 0,
                training_backward_calls=step,rerun_completed_updates=extra,
                synchronized_event_s=clock,synchronized_update_wall_s=sum(dedup[i]["step_wall_s"] for i in range(1,step+1)),
                held_to_save_s=held,holding_accounting=subtype,
                max_observed_process_resident_mib=max(samples) if samples else None,
                full_arm_peak_reserved_bytes=end["peak_reserved"],validation=normalized)
            data[f"{a}s{step:04}"]=grade
    return data


if __name__=="__main__":
    cost=measured()
    dump(OUT/"manifests/historical_training_cost.json",cost)
    print("Verified historical costs",len(cost))
