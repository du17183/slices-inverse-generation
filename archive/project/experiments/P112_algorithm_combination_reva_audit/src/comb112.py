"""P93 weights under P111 C2 conditions, common draws, and one pool per model."""
import os,socket,sys,time
import numpy as np
from core112 import *

def plan():
    source=P97/"manifests/checkpoint_admission.csv"
    orig=read(P111/"manifests/identity.json")
    for nm in ("test","pilot"):
        checked(P111/"manifests"/(nm+"_targets.json"),orig["rosters"][nm]["sha256"])
    panels={s:read(P111/"manifests"/(s+"_targets.json"))[:n] for s,n in (("pilot",8),("test",104))}
    for s,r in panels.items():save(M/(s+"_targets.json"),r)
    files=[]
    for r in rows(source):
        if r["arm"] not in ARMS:continue
        n=int(r["seed"])
        assert n in SEEDS and r["passed"]=="True" and int(r["step"])==2000
        p=Path(r["checkpoint"])
        checked(p,r["sha256"])
        files.append(dict(training_seed=n,method=r["arm"],path=str(p),sha256=r["sha256"],step=2000))
    assert len(files)==9 and len({(r["training_seed"],r["method"]) for r in files})==9
    save(M/"combination_lock.json",dict(models=files,config=orig["config"],historical_generator_source=sha(source),
       rosters={s:sha(M/(s+"_targets.json")) for s in panels},protocol=sha(M/"protocol.md"),gpu_seconds=3600,
       randomness="common seed within underlying training seed x target x draw, frozen public schedule",
       K=8,R=3))
    print("Nine checkpoint SHAs, fixed-composition Pilot=8, Test=104")

def build_specs(plan,record,stage):
    arm,fold=record["method"],record["training_seed"]
    return [dict(request_id=f"{stage}-{arm}-{fold}-{r['target_id']}-{j}",candidate_id=i*8+j,
          rng=int(key112(stage,fold,r["target_id"],j)[:15],16),target_id=r["target_id"],draw_index=j,
          target_system=r["system"],condition={"formation_energy_per_atom":r["target"]},sampling_seed=fold,
          prompt=r["prompt"],prompt_sha256=r["prompt_sha256"],reference_gap=r["reference_gap"],
          composition=r["composition"],atom_symbols=r["atom_symbols"],reconstruction_seed=r["reconstruction_seed"],
          stage=stage,method=arm) for i,r in enumerate(plan) for j in range(8)]

def dense_check(model,g,rec,trace,count=15):
    import torch
    from benchmark import tensor_inputs
    out=[]
    idx={r["request_id"]:r for r in rec}
    if not trace:raise ValueError("Missing trace for smoke")
    for req in list(idx)[:5]:
        keys=[p for a,p in trace if a==req]
        chosen=np.unique(np.linspace(0,len(keys)-1,num=min(count,len(keys)),dtype=int))
        spec=idx[req]
        p,s=tensor_inputs([spec],g,next(model.parameters()).device)
        for k in chosen:
            pos=keys[k]; logits,_,_,allow,_=trace[req,pos]
            ids=torch.tensor([[g.stoi[">"]]+spec["token_ids"][:pos]],device=p.device)
            z=model(ids,prop=p,sym=s)[0][0,-1].detach().cpu().numpy()
            assert np.isfinite(z).all()
            d=float(np.max(np.abs(z-logits)))
            if d>1e-4 or (allow and allow[np.argmax(z[list(allow)])]!=allow[np.argmax(logits[list(allow)])]):raise ValueError(("dense parity",req,pos,d))
            out.append(d)
    assert out
    return dict(points=len(out),max_abs=max(out))

def generate(stage):
    import torch
    from inference.scheduler_interface import SchedulerConfig
    from benchmark import p16
    from common97 import native_model
    from scheduling112 import Scheduler112
    check_pre()
    lock=read(M/"combination_lock.json")
    assert sha(M/"protocol.md")==lock["protocol"]
    checked(M/(stage+"_targets.json"),lock["rosters"][stage])
    root=D/stage;root.mkdir()
    device="cpu" if stage=="cpu" else "cuda:0"
    if stage!="cpu":
        assert socket.gethostname().split(".")[0]=="compute-2" and os.environ.get("CUDA_VISIBLE_DEVICES")==os.environ["P112_UUID"]
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        assert torch.cuda.device_count()==1
    torch.set_num_threads(1)
    config=lock["config"]
    p=(P111.parent/"P108_b2_grouped_prefix_drift"/config["files"]["vocabulary"]).resolve()
    checked(p,config["service"]["vocabulary_sha256"])
    g=p16.p15.Grammar(read(p))
    raw=[];receipts=[]
    for v in lock["models"]:
        arm,n=v["method"],v["training_seed"]
        if stage=="pilot" and n!=SEEDS[0]:continue
        if stage=="test":
            pilot=read(D/"pilot/generation_receipt.json")
            assert pilot["status"]=="PASS" and len(pilot["timings"])==3
        t=time.monotonic()
        model=native_model(v).to(device)
        cf=SchedulerConfig(**(config["service"]|{"checkpoint_sha256":v["sha256"]}))
        specs=build_specs(roster(stage),v,stage)
        records=[];tim=[]
        if device!="cpu":torch.cuda.reset_peak_memory_stats()
        for start in range(0,len(specs),8*26):
            chunk=specs[start:start+8*26]
            loc=time.monotonic()
            with torch.inference_mode():
                scheduler=Scheduler112(model,g,cf,device,trace=stage=="pilot" or start==0)
                for item in chunk:scheduler.submit_request(item)
                while scheduler.waiting or scheduler.active:scheduler.schedule_iteration()
                out=scheduler.collect_metrics()
                parity=dense_check(model,g,out["records"],scheduler.trace) if scheduler.trace else None
            for r in out["records"]:
                assert r["token_ids"][:len(r["prompt"])]==r["prompt"]
                r.update(record_id=r["request_id"],policy=arm)
                if r["terminal"]!="EOS_FINISHED":r["slices"]=""
            trace_file=None
            if scheduler.trace:
                k=list(scheduler.trace)
                trace_file=root/f"{n}_{arm}_{start:04d}_trace.npz"
                np.savez_compressed(trace_file,request=np.array([i for i,_ in k]),position=np.array([j for _,j in k]),
                    logits=np.stack([v0[0] for v0 in scheduler.trace.values()]),chosen=np.array([v0[-1] for v0 in scheduler.trace.values()]))
            file=root/f"{n}_{arm}_{start:04d}_records.json"
            save(file,out["records"])
            emit(root/f"{n}_{arm}_{start:04d}_iterations.csv",out["iterations"])
            records.extend(out["records"])
            tim.append(dict(requests=len(out["records"]),seconds=time.monotonic()-loc,record_path=file.name,record_sha256=sha(file),
                  trace_sha256=sha(trace_file) if trace_file else None,trace_path=trace_file.name if trace_file else None,parity=parity))
            print(stage,n,arm,len(records),round(time.monotonic()-loc,2),parity,flush=True)
        raw.extend(records)
        receipts.append(dict(model=v,wall_s=time.monotonic()-t,timings=tim,requests=len(records),
                 peak_allocated_bytes=torch.cuda.max_memory_allocated() if device!="cpu" else None))
        del model,scheduler
    assert len(raw)==len({r["record_id"] for r in raw})
    save(root/"generated.json",raw)
    save(root/"generation_receipt.json",dict(status="PASS",requests=len(raw),timings=receipts,generated_sha256=sha(root/"generated.json")))

if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="plan":plan()
    else:generate(cmd)
