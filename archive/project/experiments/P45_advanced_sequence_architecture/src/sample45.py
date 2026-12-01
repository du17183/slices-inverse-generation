"""Stage-fixed generation using only next-token inference."""
import argparse
import time

import torch

from data45 import *
from train45 import bind, check
from mtp45 import Architecture
from kv import KVDecoder
from model27 import read_weight
from constraints import Grammar
from sample30 import decode, package, p16


def main(arm):
    bind()
    b=data(D/"benchmark_and_budget.json")
    step=b["m3_equal_flop_step"] if arm=="M3F" else b["max_updates"]
    mapping="M3" if arm=="M3F" else arm
    m=Architecture(mapping).eval()
    if arm=="M0":
        weight_hash=START_SHA
    else:
        folder=HERE/"runs"/mapping/f"step_{step}"
        wp=folder/"model.pt"
        weight_hash=sha(wp)
        assert weight_hash==data(folder/"identities.json")["model_sha"]
        m.load_state_dict(read_weight(wp),strict=True)
    m.cuda()
    target=HERE/"runs"/arm
    target.mkdir(exist_ok=True)
    nn_=PLAN["gen_count"]
    roster_=data(D/"roster.json")
    g=Grammar(STOI)
    assert (p16.PLAN["t"],p16.PLAN["k"],p16.PLAN["p"],p16.PLAN["horizon"])==(.9,50,.9,415)
    controls={}
    by={dec:[] for dec in ("C0","C2")}
    clocks={k:[] for k in by}
    with torch.inference_mode(),m.deployment() as base:
        x,p,s=p16.p15.inputs(roster_[:2],g)
        r=torch.Generator(device=x.device).manual_seed(4504)
        x=torch.cat([x,torch.randint(len(STOI),(2,31),generator=r,device=x.device)],dim=1)
        slow=base(x,prop=p,sym=s)[0]
        cache=KVDecoder(base)
        fast=torch.cat([cache(x[:,:i+1],p,s)[0] for i in range(x.shape[1])],dim=1)
        err=float((fast-slow).abs().max())
        assert err<=1e-4,err
        del cache,fast,slow
        for off in range(0,nn_,PLAN["gen_batch"]):
            chunk=roster_[off:off+PLAN["gen_batch"]]
            rng=chunk[0]["rng"]
            assert all(c["rng"]==rng for c in chunk)
            for dec in (("C0","C2") if chunk[0]["batch_id"]%2==0 else ("C2","C0")):
                check()
                loc=target/dec
                loc.mkdir(exist_ok=True)
                start=time.monotonic()
                ids,info,clock=decode(KVDecoder(base),g,chunk,rng,dec)
                block=dict(id=f"b{chunk[0]['batch_id']:02d}",rng=rng,task="eform",train_seed=42,requests=chunk)
                rr=list(package(block,dec,ids,info,g,weight_hash,f"P45:{arm}"))
                for row,design in zip(rr,chunk,strict=True):
                    row.update(raw_token_ids=row["token_ids"],request_id=design["request_id"],
                               crystal_group=design["crystal_group"],batch_id=design["batch_id"])
                clock.update(elapsed=time.monotonic()-start,batch_id=chunk[0]["batch_id"])
                dump(loc/f"batch_{off:03d}.json",rr)
                by[dec].extend(rr)
                clocks[dec].append(clock)
                for n in (32,128):
                    ident=(dec,n)
                    if len(by[dec])>=n and ident not in controls:
                        sliced=by[dec][:n]
                        valid=sum(r["readout_status"]=="OK" for r in sliced)
                        case=dict(rows=n,first_eos_readout_ok=valid,interim_only=True)
                        controls[ident]=case
                        dump(loc/f"prefix_{n}.json",case)
                        if n==32 and (not valid or (dec=="C2" and valid/n<PLAN["minimum_valid_input_fraction"])):
                            raise RuntimeError(f"P45 engineering smoke regression {arm} {dec} {case}")
            print("sample",arm,len(by["C0"]),len(by["C2"]),flush=True)
        for dec,r in by.items():
            assert len(r)==nn_
            p=target/dec
            dump(p/"raw.json",r)
            dump(p/"decode_timing.json",dict(steps=0 if arm=="M0" else step,weight_sha=weight_hash,
                kv_max_abs=err,blocks=clocks[dec],seconds=sum(x["elapsed"] for x in clocks[dec]),
                future_heads_called=False))
    check()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm",choices=(*PLAN["eval_arms"],"M4"))
    main(p.parse_args().arm)
