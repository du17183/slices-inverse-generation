"""Evaluate P79 checkpoints through the historical native MatterGPT C2 decoder."""
import argparse
from pathlib import Path
import time

import torch

import genx
import trainx
import lora79
from constraints import Grammar
from data45 import START_SHA, STOI, batch
from common79 import OUT, ARMS, arm_manifest, deadline, dump, eval_inputs, phase, read, roster, sha


@torch.inference_mode()
def load_inference(cfg):
    arm=cfg["arm"]
    p=Path(cfg["path"])
    h=sha(p)
    assert cfg["sha256"]==h
    model=lora79.make("A1" if arm not in ARMS else arm).cuda().eval()
    if arm in ARMS:
        z=torch.load(p,map_location="cpu",weights_only=True)
        assert z["step"]==cfg["step"]
        lora79.load_parameters(model,arm,z["model"])
        del z
    else:
        assert h==START_SHA
    merge_error=None
    if arm in ARMS and ARMS[arm][0]=="lora":
        x,_,_,prop,sym,_=batch(eval_inputs()[:2])
        x,prop,sym=x[:,:35].cuda(),prop.cuda(),sym.cuda()
        before=model.base(x,prop=prop,sym=sym)[0]
        lora79.merge(model)
        after=model.base(x,prop=prop,sym=sym)[0]
        torch.testing.assert_close(before,after,rtol=1e-5,atol=1e-4)
        merge_error=float((before-after).abs().max())
    return model.base,merge_error


def generate(panel,cases):
    trainx.OUT=OUT
    trainx.bind()
    keys=arm_manifest(panel)
    rows=roster(panel)
    grammar=Grammar(STOI)
    assert (genx.p16.PLAN["t"],genx.p16.PLAN["k"],genx.p16.PLAN["p"],genx.p16.PLAN["horizon"])==(.9,50,.9,415)
    for key in cases:
        deadline()
        cfg=keys[key]
        base=phase(panel)/"generation"/key
        start=time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        model,merge_error=load_inference(cfg)
        delta=genx.kv_check(model,grammar,rows)
        timings=[]
        for i in range(0,len(rows),20):
            block=base/f"block_{i:03}.json"
            part=rows[i:i+20]
            if block.exists():
                q=read(block)
                assert q["weight_sha"]==cfg["sha256"] and [r["request_id"] for r in q["records"]]==[r["request_id"] for r in part]
                assert all(r["case"]==key and r["temperature"]==cfg["temperature"] for r in q["records"])
            else:
                mode={"F0":"A0","F1":"A0-T"}.get(cfg["arm"],key)
                q=genx.generate_block(model,grammar,part,mode,cfg["sha256"],f"p79-{panel}")
                for r in q["records"]:
                    r.update(case=key,temperature=cfg["temperature"],
                             sample_id=f"P79:{panel}:{key}:{r['candidate_id']:04}")
                dump(block,q)
            timings.append(q["timing"])
            print(panel,key,i+20,len(rows),round(q["timing"]["held_segment_s"],3),flush=True)
        dump(base/"done.json",dict(count=len(timings)*20,weight_sha=cfg["sha256"],
             temperature=cfg["temperature"],timings=timings,merge_max_abs=merge_error,
             kv_max_abs=delta,wall_s=time.monotonic()-start,peak_reserved_bytes=torch.cuda.max_memory_reserved()))
        del model
        torch.cuda.empty_cache()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("panel",choices=("dev","test","comparability"))
    p.add_argument("cases",nargs="+")
    a=p.parse_args()
    generate(a.panel,a.cases)
