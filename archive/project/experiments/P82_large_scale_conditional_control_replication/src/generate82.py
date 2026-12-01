"""Generate through the frozen native C2 entry point."""
import argparse
from pathlib import Path
import os
import time

import torch
import genx
from arch46 import Replica
from constraints import Grammar
from data45 import STOI,START_SHA
from core82 import OUT,dump,read,sha
from panels82 import PHASES,manifest,roster
import train82
import trainx


@torch.inference_mode()
def model_for(c):
    path=Path(c["path"])
    assert sha(path)==c["sha256"]
    if c["arm"] in ("F0","F1"):
        assert c["sha256"]==START_SHA
        return Replica("M1",42).base.cuda().eval()
    m=train82.make(c["arm"])
    obj=torch.load(path,map_location="cpu",weights_only=True)
    assert obj["arm"]==c["arm"] and obj["step"]==c["step"] and obj["seed"]==c["training_seed"]
    assert obj["source_sha256"]==START_SHA
    m.load_state_dict(obj["model"],strict=True)
    del obj
    return m.base.cuda().eval()


def evaluation_card(phase,c):
    if c["training_seed"]==0:
        return 0
    if phase=="dev":
        return c["card"]
    return 0 if c["training_seed"]==821 else 6


def run(phase):
    train82.bind(phase)
    r=OUT/phase
    check=read(r/"configs/execution_lock.json")
    assert check["cases_sha256"]==sha(r/"configs/cases.json")
    models=manifest(phase)
    request=roster(phase)
    g=Grammar(STOI)
    assert (genx.p16.PLAN["t"],genx.p16.PLAN["k"],genx.p16.PLAN["p"],genx.p16.PLAN["horizon"])==(.9,50,.9,415)
    for case,c in models.items():
        if evaluation_card(phase,c)!=int(os.environ["P82_CARD"]):
            continue
        trainx.budget()
        start=time.monotonic()
        folder=r/"generation"/case
        done=folder/"done.json"
        if done.exists():
            q=read(done)
            assert q["count"]==len(request) and q["weight_sha"]==c["sha256"]
            continue
        model=model_for(c)
        diff=genx.kv_check(model,g,request)
        timings=[]
        for i in range(0,len(request),20):
            trainx.budget()
            block=folder/f"block_{i:03d}.json"
            part=request[i:i+20]
            if block.exists():
                a=read(block)
                assert a["weight_sha"]==c["sha256"]
                assert [q["request_id"] for q in part]==[q["request_id"] for q in a["records"]]
            else:
                mode={"F0":"A0","F1":"A0-T"}.get(c["arm"],case)
                a=genx.generate_block(model,g,part,mode,c["sha256"],f"p82-{phase}")
                for q in a["records"]:
                    q.update(case=case,temperature=c["temperature"],sample_id=f"P82:{phase}:{case}:{q['candidate_id']:04d}")
                dump(block,a)
            timings.append(a["timing"])
            print(phase,case,i+20,len(request),round(a["timing"]["held_segment_s"],3),flush=True)
        dump(done,dict(count=len(request),weight_sha=c["sha256"],kv_max_abs=diff,times=timings,card=int(os.environ["P82_CARD"]),wall_s=time.monotonic()-start))
        del model
        torch.cuda.empty_cache()
    trainx.sample_gpu(f"{phase}:end")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("phase",choices=PHASES)
    run(cli.parse_args().phase)
