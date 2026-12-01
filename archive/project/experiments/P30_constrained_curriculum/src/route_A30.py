"""New six-arm, three-checkpoint generation with an overlapping CPU service."""
import argparse
import sys
from pathlib import Path

# Spawned workers inherit P15's import roots. Restore the two exact package
# identities that otherwise collide with MatterGPT's script-local modules.
_PROJECT = Path(__file__).resolve().parents[3]
for rel in ("repositories/SLICES-v4.0.2/src", "experiments/P16_constraint_validation/src"):
    sys.path.insert(0,str(_PROJECT/rel))
import slices.core
import time

import torch
import generate as p16
from io30 import A,ARMS,D,HERE,csv_out,dump
from kv import KVDecoder
from sample30 import decode,package
from pipeline30 import Pipeline,choose_cpus
from gpu30 import GPU


def benchmark(gpu):
    result=[]
    for source in (p16.PLAN["blocks"][0],p16.PLAN["blocks"][9],p16.PLAN["blocks"][18]):
        gpu.validate()
        m,g,unused,provenance=p16.p15.load_run(source["run"])
        rows=source["requests"][:2]
        rr=source["rng"]+50000
        m0,_=p16.decode(m,g,rows,rr,"C0")
        m1,_=p16.decode(KVDecoder(m),g,rows,rr,"C0")
        assert m0==m1,"C0 full vs KV mismatch"
        d0,r0=p16.decode(KVDecoder(m),g,rows,rr,"C2")
        for fast,fused in ((False,False),(True,False),(False,True),(True,True)):
            d1,r1,t=decode(KVDecoder(m),g,rows,rr,"C2",fast=fast,fused=fused)
            assert (d1,r1)==(d0,r0),"C2 exact token/trace parity failed"
            result.append(dict(run=source["run"],fast=fast,fused=fused,**t))
        del m
        torch.cuda.empty_cache()
    csv_out(A/"data/gpu_parity_timing.csv",result)


def main(uuid):
    gpu=GPU(uuid,A/"logs/gpu_telemetry.csv")
    assert len(choose_cpus(0,24))==24
    assert p16.p15.DEVICE=="cuda:0"
    nworker=D["cpu_workers"]
    pool=None
    try:
        benchmark(gpu)
        pool=Pipeline(A/"runtime/main",nworker,D["pipeline_queue"],choose_cpus(0,nworker))
        parts=[]
        all_rows=[]
        for arm in ARMS:
            started=time.monotonic()
            meta=[]
            raw_all=[]
            for index,orig in enumerate(p16.PLAN["blocks"]):
                block={**orig,"rng":D["sampling_seed_A"]+index}
                dest=A/"runs"/arm/block["id"]
                dest.mkdir(parents=True)
                if index%3==0:
                    if index:
                        del m
                    m,g,unused,prov=p16.p15.load_run(block["run"])
                gpu.validate()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                raw,logs,t=decode(KVDecoder(m),g,block["requests"],block["rng"],arm)
                torch.cuda.synchronize()
                result=list(package(block,arm,raw,logs,g,prov["weight_sha256"],f"A:{block['id']}"))
                dump(dest/"raw.json",result)
                meta.append(dict(arm=arm,block=block["id"],**t,
                    peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved()))
                for row in result:
                    pool.send(dest/"evaluation",row)
                raw_all.extend(result)
                print("A",arm,block["id"],len(result),round(t["wall_s"],3),flush=True)
            del m
            evaluated=pool.drain()
            elapsed=time.monotonic()-started
            assert len(raw_all)==len(evaluated)==300
            dump(A/"runs"/arm/"outcomes.json",evaluated)
            csv_out(A/"runs"/arm/"gpu_batches.csv",meta)
            parts.append(dict(arm=arm,pipeline_s=elapsed,cpu_workers=nworker,
                              seconds_wait_despatch=sum(x["queue_wait_s"] for x in evaluated)))
            all_rows.extend(evaluated)
        assert len(all_rows)==len({r["sample_id"] for r in all_rows})==1800
        dump(A/"data/pipeline_receipt.json",dict(parts=parts,uuid=uuid,cuda_seconds=gpu.elapsed(),
                                                warming_s=pool.warm_seconds,queue_high_water=pool.high_water,
                                                cpu_ids=choose_cpus(0,nworker)))
    finally:
        if pool is not None:
            pool.close()
        gpu.finish()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("uuid")
    main(p.parse_args().uuid)
