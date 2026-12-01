"""Use the frozen P46/P30 C2 pipeline on locked, shared requests."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import time

import torch

from trainx import DESIGN, OUT, bind, budget, dump, inputs, make_model, backbone, seed
from constraints import Grammar
from data45 import START_SHA, STOI, get, sha
from kv import KVDecoder
from sample30 import decode, p16, package

CASES = ("A0","A0-T","A1","A2","A3","A4","A1eq","A2eq","A3eq","A4eq")


def hash_key(*args):
    return int.from_bytes(sha256(("P76-X-v1:"+":".join(map(str,args))).encode()).digest()[:8],"big")


def requests(n,stage):
    val=get("A_val")
    # One group is a native batch of 20 requests sharing an RNG seed, with
    # the same val-derived crystal systems in all arms.
    n_groups=n//DESIGN["gen_batch"]
    main_count=n_groups-2*(n_groups//5)
    # Evenly interleave fixed controls through the original generation order.
    targets=sorted([-.65]*(n_groups//5)+[-1.0]*main_count+[-1.35]*(n_groups//5),
                   key=lambda z:abs(z+1))
    insertion=sorted(range(n_groups),key=lambda k:hash_key("batch_order",stage,k))
    assignment={k:targets[j] for j,k in enumerate(insertion)}
    val_sorted=sorted(val,key=lambda r:hash_key("validation_conditions",stage,r["group"]))
    out=[]
    for group in range(n_groups):
        target=assignment[group]
        stream=hash_key("draw",stage,group)%2**32
        for j in range(DESIGN["gen_batch"]):
            i=len(out)
            q=val_sorted[(group*4+j//5)%len(val_sorted)]
            out.append(dict(candidate_id=i,request_id=f"P76X-{stage}-{i:04d}",batch_id=group,
                       crystal_group=f"batch_{group:02d}",target_system=q["system"],rng=stream,
                       condition={"formation_energy_per_atom":target}))
    assert len(out)==n
    assert len({r["rng"] for r in out[::DESIGN["gen_batch"]]})==n_groups
    return out


@contextmanager
def temperature(t):
    old=p16.PLAN["t"]
    p16.PLAN["t"]=t
    try:
        yield
    finally:
        p16.PLAN["t"]=old


@torch.inference_mode()
def generate_block(model,grammar,rows,case,weight_sha,phase):
    budget()
    start=torch.cuda.Event(enable_timing=True)
    end=torch.cuda.Event(enable_timing=True)
    ts=time.monotonic()
    start.record()
    t=DESIGN["strong_frozen_temperature"] if case=="A0-T" else DESIGN["temperature"]
    with temperature(t):
        ids,detail,timing=decode(KVDecoder(model),grammar,rows,rows[0]["rng"],"C2")
    end.record()
    end.synchronize()
    native=dict(id=f"P76X-{phase}:{case}:{rows[0]['batch_id']}",rng=rows[0]["rng"],requests=rows,
                task="eform",train_seed=None if case.startswith("A0") else DESIGN["seed"])
    pack=list(package(native,"C2",ids,detail,grammar,weight_sha,f"P76X:{phase}:{case}"))
    for r,q in zip(pack,rows,strict=True):
        r.update(request_id=q["request_id"],batch_id=q["batch_id"],crystal_group=q["crystal_group"],
                 checkpoint_sha=weight_sha,case=case)
    timing.update(gpu_event_s=start.elapsed_time(end)/1000,held_segment_s=time.monotonic()-ts)
    return dict(records=pack,timing=timing,weight_sha=weight_sha)


def get_case(case,norm,lock):
    if case in ("A0","A0-T"):
        return backbone(make_model("A1",norm)).cuda().eval(),START_SHA
    arm=case[:2]
    stage=OUT/"training"/arm/("equal.pt" if case.endswith("eq") else f"step_{lock['updates']}.pt")
    weight_sha=sha(stage)
    m=make_model(arm,norm)
    state=torch.load(stage,map_location="cpu",weights_only=True)
    m.load_state_dict(state["model"],strict=True)
    return backbone(m).cuda().eval(),weight_sha


@torch.inference_mode()
def kv_check(model,grammar,rows):
    x,p,s=p16.p15.inputs(rows[:2],grammar)
    rng=torch.Generator(device=x.device).manual_seed(760242)
    x=torch.cat((x,torch.randint(len(STOI),(len(x),31),device=x.device,generator=rng)),1)
    plain=model(x,prop=p,sym=s)[0]
    cache=KVDecoder(model)
    cached=torch.cat([cache(x[:,:i+1],p,s)[0] for i in range(x.size(1))],dim=1)
    diff=float((plain-cached).abs().max())
    if diff>1e-4:
        raise ValueError(f"Native/KV regression max difference {diff}")
    return diff


def plan():
    bench=json.loads((OUT/"training/benchmark.json").read_text())
    gt=json.loads((OUT/"generation/benchmark/block_000.json").read_text())["timing"]["held_segment_s"]
    led=[json.loads(line) for line in (OUT/"logs/gpu_budget.jsonl").read_text().splitlines()]
    spent=sum(v["wall_s"] for v in led if v["event"]=="end")
    lambda_value=json.loads((OUT/"training/lambda_selection.json").read_text())["lambda_selected"]
    for n in DESIGN["request_options"]:
        for u in DESIGN["update_options"]:
            predicted=spent+1.75*u*sum(v["mean_wall_s"] for v in bench)+1.75*gt*(n//20)*len(CASES)+900
            if predicted<=DESIGN["gpu_cap_s"]:
                event={r["arm"]:r["mean_event_s"] for r in bench}
                record=dict(requests_per_case=n,updates=u,lambda_selected=lambda_value,bench_means_event=event,
                       equal_event_s=.8*min(event.values())*u,milestones=sorted({m for m in DESIGN["checkpoints"] if 0<m<=u}|{u}),
                       forecast_with_headroom_s=predicted,already_metered_s=spent,
                       parameters=dict(training_seed=DESIGN["seed"],top_k=50,top_p=.9,temperature=.9,temperature_A0_T=1.08,
                           horizon=415,window_half_width=.35,primary_target=-1.0),
                       snapshot_selection="fixed final step, equal time uses last step observed below common pre-frozen event clock",
                       no_D1_for_training=True,
                       cpu_reconstruction_benchmark="reconstruction/benchmark_receipt.json")
                record["lambda"]=record.pop("lambda_selected")
                roster=requests(n,"formal")
                path=OUT/"manifests/requests.json"
                dump(path,roster)
                record["roster_sha256"]=sha(path)
                dump(OUT/"configs/execution_lock.json",record)
                print(record,flush=True)
                return
    raise TimeoutError("Budget cannot support smallest common pilot")


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("mode",choices=("benchmark","plan","generate"))
    args=cli.parse_args()
    if args.mode=="plan":
        plan()
        return
    bind()
    seed()
    _,_,_,normalization,_,_=inputs()
    g=Grammar(STOI)
    assert (p16.PLAN["t"],p16.PLAN["k"],p16.PLAN["p"],p16.PLAN["horizon"])==(.9,50,.9,415)
    if args.mode=="benchmark":
        rows=requests(20,"benchmark")
        m,w=get_case("A0",normalization,{})
        diff=kv_check(m,g,rows)
        data=generate_block(m,g,rows,"A0",w,"benchmark")
        data["kv_max_abs"]=diff
        dump(OUT/"generation/benchmark/block_000.json",data)
        print("DECODE BENCHMARK",data["timing"],flush=True)
    else:
        lock=json.loads((OUT/"configs/execution_lock.json").read_text())
        assert sha(OUT/"manifests/requests.json")==lock["roster_sha256"]
        rows=json.loads((OUT/"manifests/requests.json").read_text())
        for case in CASES:
            m,w=get_case(case,normalization,lock)
            diff=kv_check(m,g,rows)
            target=OUT/"generation"/case
            timings=[]
            for i in range(0,len(rows),20):
                path=target/f"block_{i:03d}.json"
                part=rows[i:i+20]
                if path.exists():
                    data=json.loads(path.read_text())
                    assert data["weight_sha"]==w and [r["request_id"] for r in data["records"]]==[q["request_id"] for q in part]
                else:
                    data=generate_block(m,g,part,case,w,"formal")
                    dump(path,data)
                timings.append(data["timing"])
                print("GENERATE",case,i+len(part),"/",len(rows),flush=True)
            dump(target/"done.json",dict(count=len(rows),weight_sha=w,kv_max_abs=diff,timings=timings))
            del m
            torch.cuda.empty_cache()
        dump(OUT/"generation/finished.json",dict(cases=CASES,requests_per_case=len(rows)))


if __name__=="__main__":
    main()
