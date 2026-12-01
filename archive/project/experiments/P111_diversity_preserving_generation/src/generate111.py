"""Production B2 arms with frozen prompt ingress and complete request receipts."""
import os,socket,sys,time
from collections import Counter
import torch,numpy as np
from io111 import *
from b2_prompt import ScopedScheduler
from inference.locked_entrypoint import load_frozen_inputs
from inference.scheduler_interface import Scheduler
from benchmark import tensor_inputs

def build(x,j,seed,stage,id_):
    return dict(request_id=id_,candidate_id=j,rng=int(key("rng",seed,id_)[:15],16),target_system=x["system"],
        condition={"formation_energy_per_atom":x["target"]},target_id=x["target_id"],sampling_seed=seed,stage=stage,
        reference_gap=x["reference_gap"],prompt=x["prompt"],prompt_sha256=x["prompt_sha256"],composition=x["composition"],
        atom_symbols=x["atom_symbols"],reconstruction_seed=x["reconstruction_seed"])

def run(model,g,cfg,records,mode,trace=False,adapter=True):
    torch.cuda.synchronize()
    start=time.perf_counter()
    scheduler=ScopedScheduler(model,g,cfg,"cuda:0",policy=mode,trace=trace) if adapter else Scheduler(model,g,cfg,"cuda:0",trace=trace)
    for r in records:scheduler.submit_request(r)
    while scheduler.waiting or scheduler.active:scheduler.schedule_iteration()
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    return scheduler.collect_metrics(),elapsed,scheduler.trace

def canary(model,g,cfg,plan):
    rows=[build(x,k,11100,"pilot",f"canary_{k}") for k,x in enumerate(plan[:4])]
    stripped=[x|{"prompt":[]} for x in rows]
    a,_,_=run(model,g,cfg,stripped,"default",adapter=False)
    b,_,_=run(model,g,cfg,stripped,"default")
    assert [(r["token_ids"],r["terminal"]) for r in a["records"]]==[(r["token_ids"],r["terminal"]) for r in b["records"]]
    p=ScopedScheduler(model,g,cfg,"cuda:0",trace=True,policy="greedy")
    for x in rows:p.submit_request(x)
    p.schedule_iteration()
    errors=[]
    dev=torch.device("cuda:0")
    with torch.inference_mode():
        for r in rows:
            got=p.trace[r["request_id"],len(r["prompt"])]
            z=torch.tensor([[g.stoi[">"]]+r["prompt"]],device=dev)
            e,sym=tensor_inputs([r],g,dev)
            v=model(z,prop=e,sym=sym)[0][0,-1].cpu().numpy()
            delta=float(np.abs(v-got[0]).max())
            exp=got[3][int(np.argmax(v[list(got[3])]))]
            if got[4]!=exp or delta>1e-4:raise ValueError((delta,got[4],exp))
            errors.append(delta)
    save(D/"pilot/scheduler_canary.json",dict(status="PASS",no_prompt_exact_endpoints=4,prompt_fp32_pairs=4,
                 max_logit_abs=max(errors),code_identity="P108 Scheduler._step, with isolated prefill/filter/readout adaptation"))

def main(stage):
    assert socket.gethostname().split(".")[0]=="compute-2"
    assert os.environ["CUDA_VISIBLE_DEVICES"]==os.environ["P111_UUID"]
    lock=read(M/"identity.json")
    assert protocol()==lock["protocol"]
    path=M/(stage+"_targets.json")
    assert sha(path)==lock["rosters"][stage]["sha256"]
    plan=read(path)
    if stage=="test":
        v=read(M/"validation_lock.json")
        assert v["formal_go"] and v["experiment_protocol"]==lock["protocol"]
        plan=plan[:v["test_n"]]
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.device_count()==1
    model,g,cfg=load_frozen_inputs();model=model.cuda()
    assert cfg.checkpoint_sha256==lock["config"]["service"]["checkpoint_sha256"]
    root=D/stage;root.mkdir()
    if stage=="pilot":canary(model,g,cfg,plan)
    k=4 if stage=="pilot" else 8
    seeds=[11101,11102,11103] if stage=="test" else ([11100] if stage=="pilot" else [11104])
    outs=[];timings=[]
    batches=[("greedy",plan,0,1),*(("default",plan,seed,k) for seed in seeds)]
    if stage=="pilot":
        sub=sorted(plan,key=lambda x:key("knob",x["target_id"]))[:24]
        batches.extend((mode,sub,seeds[0],k) for mode in ("nucleus","temperature"))
    for mode,panel,seed,kk in batches:
        # IDs for sensitivity use the identical draw RNG stream as main.
        rr=[build(x,i*kk+j,seed,stage,f"P111-{stage}-{seed}-{x['target_id']}-{j}")
            |dict(draw_index=j) for i,x in enumerate(panel) for j in range(kk)]
        torch.cuda.reset_peak_memory_stats()
        out,t,_=run(model,g,cfg,rr,mode)
        rows_=out["records"]
        for r in rows_:
            assert r["token_ids"][:len(r["prompt"])]==r["prompt"]
            r.update(policy=mode,record_id=f"{mode}:{r['request_id']}")
            if r["terminal"]!="EOS_FINISHED":
                r["slices"]=""
            elif r["slices"]:
                words=r["slices"].split()
                atoms=[g.itos[j] for j in r["prompt"] if g.itos[j] in g.elements]
                assert Counter(atoms)==Counter(r["atom_symbols"])
                assert words[:len(r["prompt"])]==[g.itos[j] for j in r["prompt"]]
        a=[r["completion_s"] for r in rows_]
        label=f"{mode}_{seed}"
        path=root/(label+".json")
        save(path,rows_)
        emit(root/(label+"_iterations.csv"),out["iterations"])
        timings.append(dict(mode=mode,seed=seed,requests=len(rr),wall_s=t,p50_s=float(np.median(a)),p95_s=float(np.quantile(a,.95)),
              raw_path=str(path.relative_to(H)),sha256=sha(path),peak_bytes=torch.cuda.max_memory_allocated(),
              allocated_prompt_tokens=sum(len(r["prompt"]) for r in rr),
              raw_terminal=Counter(r["terminal"] for r in rows_)))
        outs.extend(rows_)
        print(stage,mode,seed,len(rr),round(t,2),flush=True)
    if len(outs)!=len({r["record_id"] for r in outs}):raise ValueError("ID duplicate")
    save(root/"generated.json",outs)
    save(root/"generation_receipt.json",dict(status="PASS",requests=len(outs),check=protocol(),model_sha=cfg.checkpoint_sha256,
               inference_updates=0,timings=timings,clock="GPU decode and independent prompt prefill; no reconstruction"))
if __name__=="__main__":main(sys.argv[1])
