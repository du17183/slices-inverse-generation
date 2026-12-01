"""Produce fixed common-random-number requests using the archived C0/C2 sampler."""
import argparse
import time

import torch

from arch46 import Replica
from constraints import Grammar
from data45 import STOI
from gpu46 import bind, guard
from kv import KVDecoder
from model27 import read_weight
from sample30 import decode, package, p16
from study46 import DATA, PLAN, START_SHA, data, dump, runpath, sha


def checkpoint(seed,arm):
    if arm=="M0":
        return 0,START_SHA,None
    home=runpath(seed,"M3" if arm=="M3T" else arm)
    receipt=data(home/"receipt.json")
    assert receipt["init_sha"]==START_SHA and receipt["seed"]==seed
    step=receipt["active_match"]["step"] if arm=="M3T" else receipt["updates"]
    path=home/f"step_{step}"
    digest=sha(path/"model.pt")
    assert digest==data(path/"identities.json")["model_sha"]
    return step,digest,path/"model.pt"


def wait_timing(path):
    while not path.exists():
        if (DATA/"cpu_failure.json").exists():
            raise RuntimeError("CPU counterpart for P46 timing panel reported failure")
        guard()
        time.sleep(1)


def run(index):
    bind()
    item=data(DATA/"operation_order.json")[index]
    seed,arm,first,timing=(item[k] for k in ("seed","arm","first","timing"))
    step,digest,weight=checkpoint(seed,arm)
    if timing is not None:
        wait_timing(DATA/"timing_pipeline_ready.json")
    m=Replica(arm,seed).eval()
    if weight is not None:
        m.load_state_dict(read_weight(weight),strict=True)
    m.cuda()
    loc=runpath(seed,arm,timing)
    loc.mkdir(parents=True,exist_ok=True)
    manifest=data(DATA/"design_manifest.json")
    assert sha(DATA/"roster.json")==manifest["roster_sha"]
    rows=data(DATA/"roster.json")[str(seed)]
    if timing is not None:
        rows=rows[:PLAN["timing_requests"]]
    g=Grammar(STOI)
    assert (p16.PLAN["t"],p16.PLAN["k"],p16.PLAN["p"],p16.PLAN["horizon"])==(.9,50,.9,415)
    with torch.inference_mode(),m.deployment() as base:
        x,p,s=p16.p15.inputs(rows[:2],g)
        rng=torch.Generator(device=x.device).manual_seed(46031)
        x=torch.cat([x,torch.randint(len(STOI),(2,31),generator=rng,device=x.device)],dim=1)
        plain=base(x,prop=p,sym=s)[0]
        cache=KVDecoder(base)
        cached=torch.cat([cache(x[:,:i+1],p,s)[0] for i in range(x.shape[1])],dim=1)
        err=float((plain-cached).abs().max())
        assert err<=1e-4,err
        del cache,cached,plain
        for dec in (first,"C2" if first=="C0" else "C0"):
            cell=loc/dec
            cell.mkdir()
            records=[]
            clocks=[]
            wall_start=time.time()
            for off in range(0,len(rows),PLAN["gen_batch"]):
                guard()
                chunk=rows[off:off+PLAN["gen_batch"]]
                rid=chunk[0]["rng"]
                assert all(t["rng"]==rid for t in chunk)
                begin=time.monotonic()
                ids,info,clk=decode(KVDecoder(base),g,chunk,rid,dec)
                block=dict(id=f"P46-{seed}-b{chunk[0]['batch_id']:02d}",rng=rid,task="eform",
                           train_seed=None if arm=="M0" else seed,requests=chunk)
                pack=list(package(block,dec,ids,info,g,digest,f"P46:{seed}:{arm}"))
                for row,req in zip(pack,chunk,strict=True):
                    row.update(request_id=req["request_id"],crystal_group=req["crystal_group"],
                               phi_bin=req["target_system"],batch_id=req["batch_id"])
                    assert len(row["token_ids"])==415
                clk.update(seconds=time.monotonic()-begin,batch_id=chunk[0]["batch_id"])
                clocks.append(clk)
                records.extend(pack)
                dump(cell/f"batch_{off:03d}.json",pack)
            assert [r["candidate_id"] for r in records]==list(range(len(rows)))
            if timing is not None:
                official=data(runpath(seed,arm)/dec/"raw.json")[:len(rows)]
                assert all(x["token_ids"]==y["token_ids"] and x["rng_seed"]==y["rng_seed"]
                           for x,y in zip(records,official,strict=True)),"Timing panel differs from primary token tape"
            dump(cell/"raw.json",records)
            dump(cell/"decode_timing.json",dict(seed=seed,arm=arm,decode=dec,which_timing_repeat=timing,
            model_step=step,weight_sha=digest,kv_max_abs=err,future_heads_called=False,
            wall_start=wall_start,wall_end=time.time(),blocks=clocks,seconds=sum(x["seconds"] for x in clocks)))
            print(seed,arm,dec,len(records),timing,flush=True)
            if timing is not None:
                wait_timing(cell/"eval_done.json")
    guard()


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("operation",type=int)
    run(cli.parse_args().operation)
