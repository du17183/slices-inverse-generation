"""Frozen C2 inference from saved weights. No model training."""
import argparse
from collections import defaultdict
import time

import torch
import genx
import trainx
from constraints import Grammar
from data45 import START_SHA, STOI
from common77 import ARMS, OLD, OUT, checkpoint, data, dump, read, sha, deadline


def model_for(arm,step,norm):
    if arm=="A0":
        m=trainx.make_model("A1",norm)
        return trainx.backbone(m).cuda().eval(),m,START_SHA
    p=checkpoint(arm,step)
    expected=read(OUT/"manifests/checkpoints.json")[str(p.relative_to(OLD))]["sha256"]
    assert sha(p)==expected
    state=torch.load(p,map_location="cpu",weights_only=True)
    assert state["step"]==step
    m=trainx.make_model(arm,norm)
    m.load_state_dict(state["model"],strict=True)
    del state
    return trainx.backbone(m).cuda().eval(),m,expected


def bootstrap_gpu():
    trainx.OUT=OUT
    trainx.bind()
    trainx.seed()
    assert (genx.p16.PLAN["t"],genx.p16.PLAN["k"],genx.p16.PLAN["p"],genx.p16.PLAN["horizon"])==(.9,50,.9,415)
    return trainx.inputs()


def per_step(step,arms,bench,basereplay):
    _,_,_,norm,_,_=bootstrap_gpu()
    roster=data()
    assert sha(OUT/"manifests/request_tape.json")==read(OUT/"configs/execution_lock.json")["roster_sha256"]
    grammar=Grammar(STOI)
    groups=defaultdict(list)
    for r in roster:
        groups[r["batch_id"]].append(r)
    native_id={r["candidate_id"]:i for i,r in enumerate(roster)}
    if basereplay:
        m,holder,w=model_for("A0",0,norm)
        rows=next(iter(groups.values()))
        block=genx.generate_block(m,grammar,rows,"A0",w,"p77_replay")
        original=read(OLD/"generation/A0"/f"block_{rows[0]['candidate_id']:03}.json")
        match=sum(a["token_ids"]==b["token_ids"] for a,b in zip(block["records"],original["records"],strict=True))
        dump(OUT/"generation/benchmark/frozen_replay.json",dict(block=block,matched=match,n=len(rows),
            old_weight=original["weight_sha"],seed=rows[0]["rng"]))
        assert original["weight_sha"]==w
        print("Frozen replay full Token equality",match,len(rows),flush=True)
        del holder,m
        torch.cuda.empty_cache()
    for arm in arms:
        start=time.monotonic()
        case=f"{arm}s{step:04}"
        m,holder,w=model_for(arm,step,norm)
        diff=genx.kv_check(m,grammar,roster)
        timing=[]
        for position,(gid,rows) in enumerate(groups.items()):
            if bench and position>0:
                break
            deadline()
            path=OUT/"generation"/case/f"block_{position*20:03}.json"
            if path.exists():
                block=read(path)
                assert block["weight_sha"]==w and [r["request_id"] for r in block["records"]]==[r["request_id"] for r in rows]
            else:
                block=genx.generate_block(m,grammar,rows,case,w,"p77")
                for r in block["records"]:
                    original_index=r["candidate_id"]
                    r.update(candidate_id=native_id[original_index],predecessor_candidate_id=original_index)
                dump(path,block)
            timing.append(block["timing"])
            print(case,gid,(position+1)*20,"/ 300",round(block["timing"]["held_segment_s"],3),flush=True)
        key="benchmark.json" if bench else "done.json"
        dump(OUT/"generation"/case/key,dict(count=len(timing)*20,weight_sha=w,timings=timing,kv_max_abs=diff,wall_s=time.monotonic()-start))
        del holder,m
        torch.cuda.empty_cache()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("step",type=int,choices=(250,500,1000))
    p.add_argument("arms",nargs="+",choices=ARMS)
    p.add_argument("--benchmark",action="store_true")
    p.add_argument("--replay-frozen",action="store_true")
    a=p.parse_args()
    per_step(a.step,a.arms,a.benchmark,a.replay_frozen)
