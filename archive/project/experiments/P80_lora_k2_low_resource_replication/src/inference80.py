"""Run the original P79 C2 decoder on sealed P80 cases."""
import argparse
from pathlib import Path
import time

import torch
import genx
from arch46 import Replica
from constraints import Grammar
from data45 import START_SHA,STOI,batch
import lora79
import train80
import trainx
from common80 import OUT, dump, family, getval, method, read, sha, train_seed
from panel80 import PHASES,phase_manifest,phase_roster


@torch.inference_mode()
def load_model(cfg):
    a=cfg["arm"]
    p=Path(cfg["path"])
    assert sha(p)==cfg["sha256"]
    if a in ("F0","F1"):
        assert cfg["sha256"]==START_SHA
        return Replica("M1",42).base.cuda().eval(),None
    m=train80.make(a).cuda().eval()
    z=torch.load(p,map_location="cpu",weights_only=True)
    assert z["arm"]==a and z["seed"]==train_seed(a) and z["step"]==cfg["step"]
    assert z["source_sha256"]==START_SHA
    lora79.load_parameters(m,family(a),z["model"])
    del z
    diff=None
    if method(a)=="LoRA25":
        x,_,_,p,s,_=batch(getval()[:2])
        x,p,s=x[:,:40].cuda(),p.cuda(),s.cuda()
        first=m.base(x,prop=p,sym=s)[0]
        lora79.merge(m)
        merged=m.base(x,prop=p,sym=s)[0]
        torch.testing.assert_close(first,merged,rtol=1e-5,atol=1e-4)
        diff=float((first-merged).abs().max())
    return m.base,diff


def run(name):
    train80.bind(name)
    root=OUT/name
    cases=phase_manifest(name)
    rows=phase_roster(name)
    g=Grammar(STOI)
    assert (genx.p16.PLAN["t"],genx.p16.PLAN["k"],genx.p16.PLAN["p"],genx.p16.PLAN["horizon"])==(.9,50,.9,415)
    assert read(root/"configs/execution_lock.json")["cases_sha256"]==sha(root/"configs/cases.json")
    for key,cfg in cases.items():
        trainx.budget()
        folder=root/"generation"/key
        done=folder/"done.json"
        if done.exists():
            good=read(done)
            assert good["count"]==len(rows) and good["weight_sha"]==cfg["sha256"]
            continue
        started=time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        model,merge_delta=load_model(cfg)
        kv_delta=genx.kv_check(model,g,rows)
        timings=[]
        for i in range(0,len(rows),20):
            trainx.budget()
            part=rows[i:i+20]
            p=folder/f"block_{i:03d}.json"
            if p.exists():
                q=read(p)
                assert q["weight_sha"]==cfg["sha256"] and [r["request_id"] for r in q["records"]]==[r["request_id"] for r in part]
            else:
                mode={"F0":"A0","F1":"A0-T"}.get(cfg["arm"],key)
                q=genx.generate_block(model,g,part,mode,cfg["sha256"],"p80-"+name)
                seed=None if cfg["arm"] in ("F0","F1") else train_seed(cfg["arm"])
                for r in q["records"]:
                    r.update(case=key,temperature=cfg["temperature"],train_seed=seed,
                        sample_id=f"P80:{name}:{key}:{r['candidate_id']:04d}")
                dump(p,q)
            timings.append(q["timing"])
            print(name,key,i+20,len(rows),round(q["timing"]["held_segment_s"],3),flush=True)
        dump(done,dict(weight_sha=cfg["sha256"],count=len(rows),times=timings,merge_delta=merge_delta,
             kv_delta=kv_delta,wall_s=time.monotonic()-started,peak_reserved=torch.cuda.max_memory_reserved()))
        del model
        torch.cuda.empty_cache()
    trainx.sample_gpu(name+":end")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=PHASES)
    run(p.parse_args().phase)
