"""P82 native decoder with separately sealed P83 panel and GPU leases."""
import argparse
import os
import time
from generate82 import model_for, genx, Grammar, STOI, torch, trainx
from core83 import AUTH, OUT, PHASES, dump, read, roster, manifest, sha, case_name
import hashlib

def run(phase):
    card=int(os.environ["P83_CARD"])
    trainx.OUT=OUT
    trainx.bind()
    trainx.sample_gpu(f"{phase}:start")
    models=manifest(phase)
    request=roster(phase)
    g=Grammar(STOI)
    assert (genx.p16.PLAN["t"],genx.p16.PLAN["k"],genx.p16.PLAN["p"],genx.p16.PLAN["horizon"])==(.9,50,.9,415)
    if phase=="benchmark":
        keys=[case_name(m,821) for m in ("MLE","K2")]
    else:
        assert phase in read(OUT/"configs/compute_lock.json")["phases"]
        keys=[case for case,c in models.items() if c["card"]==card]
    rates=[]
    fingerprint=hashlib.sha256()
    for case in keys:
        c=models[case]
        trainx.budget()
        t0=time.monotonic()
        root=OUT/phase/"generation"/(case if phase!="benchmark" else f"{case}-gpu{card}")
        done=root/"done.json"
        if done.exists():
            assert phase!="benchmark" and read(done)["weight_sha"]==c["sha256"] and read(done)["count"]==len(request)
            continue
        model=model_for(c)
        setup=time.monotonic()-t0
        diff=genx.kv_check(model,g,request)
        timings=[]
        for i in range(0,len(request),20):
            trainx.budget()
            block=root/f"block_{i:03d}.json"
            part=request[i:i+20]
            if block.exists():
                a=read(block)
                assert a["weight_sha"]==c["sha256"]
                assert [q["request_id"] for q in part]==[q["request_id"] for q in a["records"]]
            else:
                a=genx.generate_block(model,g,part,case,c["sha256"],f"p83-{phase}")
                for q in a["records"]:
                    q.update(case=case,temperature=c["temperature"],train_seed=c["training_seed"],
                             sample_id=f"P83:{phase}:{case}:{q['candidate_id']:04d}")
                dump(block,a)
            timings.append(a["timing"])
            for q in a["records"]:
                fingerprint.update(str(q["token_ids"]).encode())
            print(phase,case,i+20,len(request),round(a["timing"]["held_segment_s"],3),flush=True)
        rates.extend(q["held_segment_s"] for q in timings)
        dump(done,dict(count=len(request),weight_sha=c["sha256"],kv_max_abs=diff,times=timings,
            card=card,setup_wall_s=setup,wall_s=time.monotonic()-t0))
        del model
        torch.cuda.empty_cache()
    trainx.sample_gpu(f"{phase}:end")
    if phase=="benchmark":
        dump(OUT/"manifests"/f"benchmark_{card}.json",dict(card=card,device=AUTH["cards"][str(card)],
            token_sha256=fingerprint.hexdigest(),max_batch_s=max(rates),rates=rates,torch=str(torch.__version__),cuda=torch.version.cuda))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("benchmark",*PHASES))
    run(p.parse_args().phase)
