"""Evaluate fresh C0 candidates from one immutable M1 checkpoint."""
import argparse
import sys
import time
from pathlib import Path

_PROJECT=Path(__file__).resolve().parents[3]
for rel in ("repositories/SLICES-v4.0.2/src","experiments/P16_constraint_validation/src"):
    sys.path.insert(0,str(_PROJECT/rel))
import slices.core

import torch
from constraints import Grammar
from gpu30 import GPU
from io32 import DATA,HERE,M,D,STOI,csv_out,dump,read,seed
from kv import KVDecoder
from model24 import load_m1
from pipeline30 import Pipeline,choose_cpus
from sample30 import decode,package


def evaluate(uuid):
    gate=read(DATA/"mrt_cpu_gate.json")
    assert gate["passed"]
    prompt=read(DATA/"condition_manifest.json")
    assert len(prompt)==M["condition_pools"]
    init=D["seed_train"]
    gpu=GPU(uuid,HERE/"logs/pool_gpu_telemetry.csv")
    n=M["cpu_workers"]
    cpus=choose_cpus(0,n)
    assert len(cpus)==n
    pool=None
    out=HERE/"runs/pool"
    out.mkdir(exist_ok=False)
    try:
        pool=Pipeline(HERE/"runtime/pool",n,5*n,cpus)
        model,identity=load_m1("eform",init)
        assert identity==gate["initial_weights"][str(init)]
        model.eval().cuda()
        grammar=Grammar(STOI)
        timestamps=[]
        r0=0
        for i in range(0,len(prompt),2):
            gpu.validate()
            rows=[]
            for c in prompt[i:i+2]:
                for j in range(M["candidates_per_condition"]):
                    rows.append(dict(candidate_id=r0,condition={"eform":c["target"]},target_system=c["system"],
                                     condition_id=c["condition_id"],split=c["split"],draw=j))
                    r0+=1
            block=dict(id=f"pool{i//2:03d}",task="eform",train_seed=init,requests=rows,rng=seed("pool_draw",i)%2**32)
            truth,logs,metrics=decode(KVDecoder(model),grammar,rows,block["rng"],"C0")
            records=[{**record,"condition_id":row["condition_id"],"split":row["split"],"draw":row["draw"]}
                     for row,record in zip(rows,package(block,"C0",truth,logs,grammar,identity["sha256"],"P32C0"),strict=True)]
            here=out/block["id"]
            here.mkdir()
            dump(here/"raw.json",records)
            timestamps.append(dict(block=block["id"],**metrics))
            for r in records:
                pool.send(here/"evaluation",r)
            if i%16==0:
                print(f"pool {i+2}/{len(prompt)} conditions; {gpu.elapsed():.1f}s elapsed",flush=True)
        del model
        torch.cuda.empty_cache()
        result=pool.drain()
        gpu.validate()
        assert len(result)==r0 and len({r["sample_id"] for r in result})==r0
        dump(out/"outcomes.json",result)
        csv_out(out/"gpu_batches.csv",timestamps)
        dump(out/"receipt.json",dict(uuid=uuid,exclusive_card_seconds=gpu.elapsed(),workers=cpus,
             worker_warm_s=pool.warm_seconds,requests=r0,physical_steps=sum(r["physical_steps"] for r in timestamps),
             row_tokens=sum(r["calculated_row_tokens"] for r in timestamps),identity=identity))
    finally:
        if pool is not None:
            pool.close()
        gpu.finish()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("uuid")
    evaluate(p.parse_args().uuid)
