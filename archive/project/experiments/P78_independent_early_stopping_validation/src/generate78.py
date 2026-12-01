"""P78 inference using the sealed P76-X C2 adapter and native weights."""
import argparse
from collections import defaultdict
import time

import torch
import genx
import trainx
from constraints import Grammar
from data45 import START_SHA,STOI
from common78 import OUT,OUT as ROOT,arm_manifest,asset_id,checkpoint,dump,phase,read,roster,sha


def model_for(info,norm):
    a,s=info["arm"],info["step"]
    if a=="A0":
        m=trainx.make_model("A1",norm)
        return trainx.backbone(m).cuda().eval(),m,START_SHA
    path=checkpoint(a,s)
    expected=info["sha256"]
    assert expected==asset_id(a,s)==sha(path)
    z=torch.load(path,map_location="cpu",weights_only=True)
    assert z["step"]==s
    m=trainx.make_model(a,norm)
    m.load_state_dict(z["model"],strict=True)
    del z
    return trainx.backbone(m).cuda().eval(),m,expected


def execute(k,cases,bench):
    trainx.OUT=ROOT
    trainx.bind()
    trainx.seed()
    _,_,_,norm,_,_=trainx.inputs()
    keys=arm_manifest(k)
    rows=roster(k)
    grammar=Grammar(STOI)
    assert (genx.p16.PLAN["t"],genx.p16.PLAN["k"],genx.p16.PLAN["p"],genx.p16.PLAN["horizon"])==(.9,50,.9,415)
    for key in cases:
        trainx.budget()
        cfg=keys[key]
        base=phase(k)/"generation"/key
        start=time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        model,holder,digest=model_for(cfg,norm)
        delta=genx.kv_check(model,grammar,rows)
        times=[]
        for i in range(0,20 if bench else len(rows),20):
            block=base/f"block_{i:03}.json"
            part=rows[i:i+20]
            if block.exists():
                q=read(block)
                assert q["weight_sha"]==digest and [r["request_id"] for r in q["records"]]==[r["request_id"] for r in part]
                assert all(r["case"]==key and r["temperature"]==cfg["temperature"] for r in q["records"])
            else:
                mode="A0-T" if cfg["temperature"]==1.08 else key
                q=genx.generate_block(model,grammar,part,mode,f"{digest}",f"p78-{k}")
                for r in q["records"]:
                    r.update(case=key,temperature=cfg["temperature"],
                             sample_id=f"P78:{k}:{key}:{r['candidate_id']:04}")
                dump(block,q)
            times.append(q["timing"])
            print(k,key,i+20,len(rows),round(q["timing"]["held_segment_s"],3),flush=True)
        dump(base/("benchmark.json" if bench else "done.json"),{
             "count":len(times)*20,"weight_sha":digest,"temperature":cfg["temperature"],
             "timings":times,"kv_max_abs":delta,"wall_s":time.monotonic()-start,
             "peak_reserved_bytes":torch.cuda.max_memory_reserved()})
        del holder,model
        torch.cuda.empty_cache()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("panel",choices=("dev","test"))
    p.add_argument("cases",nargs="+")
    p.add_argument("--benchmark",action="store_true")
    args=p.parse_args()
    execute(args.panel,args.cases,args.benchmark)
