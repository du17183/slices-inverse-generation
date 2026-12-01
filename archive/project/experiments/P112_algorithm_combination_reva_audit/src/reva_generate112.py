"""Paired C2 completion from the exact selected REVA checkpoint per arm."""
import os,time
import torch
from core112 import *
from arch46 import Replica
from benchmark import p16
from inference.scheduler_interface import SchedulerConfig
from scheduling112 import Scheduler112
from comb112 import dense_check
from reva_train112 import ARM_VIEWS

def main():
    check_pre()
    assert os.environ["CUDA_VISIBLE_DEVICES"]==os.environ["P112_UUID"] and torch.cuda.device_count()==1
    assert read(M/"H3_pilot_gate.json")["status"]=="PASS"
    lock=read(M/"combination_lock.json");checked(M/"test_targets.json",lock["rosters"]["test"])
    gg=lock["config"]
    v=(E/"P108_b2_grouped_prefix_drift"/gg["files"]["vocabulary"]).resolve()
    checked(v,gg["service"]["vocabulary_sha256"])
    grammar=p16.p15.Grammar(read(v))
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    root=D/"reva"; root.mkdir()
    rec=[];runtime=[]
    for seed in (11201,11202,11203):
        loc=D/"models"/str(seed);assert read(loc/"receipt.json")["status"]=="PASS"
        for arm in ARM_VIEWS:
            t=time.monotonic()
            f=read(loc/arm/"done.json");ck=Path(f["ckpt"]);checked(ck,f["checkpoint_sha"])
            x=torch.load(ck,weights_only=True,map_location="cpu")
            assert (x["seed"],x["arm"],x["step"])==(seed,arm,f["best"]["step"])
            model=Replica("M1",42).eval()
            model.load_state_dict(x["model"],strict=True)
            model=model.base.cuda()
            cfg=SchedulerConfig(**(gg["service"]|{"checkpoint_sha256":f["checkpoint_sha"]}))
            torch.cuda.reset_peak_memory_stats()
            draws=[]
            for i,q in enumerate(roster("test")):
                for j in range(3):
                    draws.append(dict(request_id=f"REVA-{seed}-{arm}-{q['target_id']}-{j}",candidate_id=3*i+j,
                      rng=int(key112("reva-test",seed,q["target_id"],j)[:15],16),target_id=q["target_id"],draw_index=j,
                      target_system=q["system"],condition={"formation_energy_per_atom":q["target"]},sampling_seed=seed,
                      prompt=q["prompt"],prompt_sha256=q["prompt_sha256"],reference_gap=q["reference_gap"],
                      composition=q["composition"],atom_symbols=q["atom_symbols"],reconstruction_seed=q["reconstruction_seed"],
                      stage="reva",method=arm))
            current=[];phase=[]
            with torch.inference_mode():
                for st in range(0,len(draws),156):
                    scheduler=Scheduler112(model,grammar,cfg,"cuda:0",trace=not st)
                    for r in draws[st:st+156]:scheduler.submit_request(r)
                    while scheduler.waiting or scheduler.active:scheduler.schedule_iteration()
                    panel=scheduler.collect_metrics()
                    parity=dense_check(model,grammar,panel["records"],scheduler.trace,count=6) if not st else None
                    if scheduler.trace:
                        a=list(scheduler.trace)
                        import numpy as np
                        np.savez_compressed(root/f"{seed}_{arm}_{st}_trace.npz",request=np.asarray([k[0] for k in a]),
                           position=np.asarray([k[1] for k in a]),logits=np.stack([v0[0] for v0 in scheduler.trace.values()]),
                           chosen=np.asarray([v0[-1] for v0 in scheduler.trace.values()]))
                    for r in panel["records"]:
                        assert r["token_ids"][:len(r["prompt"])]==r["prompt"]
                        r.update(record_id=r["request_id"],policy=arm)
                        if r["terminal"]!="EOS_FINISHED":r["slices"]=""
                    emit(root/f"{seed}_{arm}_{st}_iterations.csv",panel["iterations"])
                    current.extend(panel["records"])
                    phase.append(dict(start=st,parity=parity))
            assert len(current)==312
            out=root/f"{seed}_{arm}.json";save(out,current)
            rec.extend(current)
            runtime.append(dict(seed=seed,arm=arm,sha=sha(out),requests=len(current),wall_s=time.monotonic()-t,
                    checkpoint_sha=f["checkpoint_sha"],peak_allocated=torch.cuda.max_memory_allocated(),phases=phase))
            print(runtime[-1],flush=True)
            del model,scheduler
    assert len(rec)==3744==len({r["record_id"] for r in rec})
    save(root/"generated.json",rec)
    save(root/"generation_receipt.json",dict(status="PASS",requests=len(rec),timings=runtime,generated_sha256=sha(root/"generated.json")))

if __name__=="__main__":main()
