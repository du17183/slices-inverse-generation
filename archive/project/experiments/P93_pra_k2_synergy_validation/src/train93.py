"""Exact matched training, resumable after common committed snapshots."""
import json
import os
from pathlib import Path
import time

import torch
from mtp45 import loss
from data45 import START_SHA
from combination import build
from prep import ROOT,read,dump,sha,verify
import core82
import train79
import train82
import trainx


def atomic_state(p,obj):
    tmp=p.with_suffix(".partial")
    torch.save(obj,tmp)
    tmp.replace(p)


def run(out,cfg,arm):
    assert int(os.environ["P86_CARD"])==cfg["training_cards"][arm]
    assert read(ROOT/"manifests/engineering_cpu.json")["status"]=="PASS"
    verify(out/"manifests/freeze.sha256",out)
    started=time.monotonic()
    origin=float(os.environ["P93_LEASE_START"])
    holdout=read(Path(read(out/"manifests/input_identity.json")["validation_path"]))
    samples=core82.rows(20000)
    tape,tape_lock=core82.tape(20000,cfg["seed"])
    assert tape_lock["tape_sha256"]==read(out/"manifests/input_identity.json")["tape_sha256"]
    assert cfg["train_options"]==json.loads(json.dumps(train79.OPTIONS))
    trainx.OUT=out
    trainx.bind()
    torch.set_num_threads(1)
    train82.seed(cfg["seed"])
    model=build(arm,cfg["seed"]).cuda().train()
    opt=train79.opt_for(model)
    train82.seed(cfg["seed"])
    d=out/"training"/arm
    d.mkdir(parents=True,exist_ok=True)
    assert not (d/"done.json").exists()
    resume=d/"resume.pt"
    log=d/"updates.jsonl"
    step0=0
    prior=0.
    totals=dict(tokens=0,auxiliary_tokens=0,exposures=0,gpu_event_s=0.,step_wall_s=0.)
    def elapsed():
        return prior+time.time()-origin
    def payload(step):
        return dict(step=step,arm=arm,seed=cfg["seed"],model=model.state_dict(),source_sha256=START_SHA)
    def save(stem,step,validate=True):
        validation=train82.validate(model,holdout) if validate else {}
        info=dict(step=step,physical_updates=step,totals=totals.copy(),validation=validation,
                  complete_training_clock_s=elapsed(),nominal_clock_s=cfg["full_clock"] if stem=="full120" else None)
        obj=payload(step)|dict(statistics=info)
        atomic_state(d/f"{stem}.pt",obj)
        dump(d/f"{stem}.json",info)
        return obj
    if resume.exists():
        old=torch.load(resume,map_location="cpu",weights_only=True)
        assert (old["arm"],old["seed"],old["source_sha256"])==(arm,cfg["seed"],START_SHA)
        model.load_state_dict(old["model"],strict=True)
        opt.load_state_dict(old["optimizer"])
        torch.set_rng_state(old["cpu_rng"])
        torch.cuda.set_rng_state(old["cuda_rng"])
        step0=old["step"]
        prior=old["resume_elapsed_s"]
        totals=old["statistics"]["totals"].copy()
        lines=log.read_text().splitlines() if log.exists() else []
        assert len(lines)>=step0
        if len(lines)>step0:
            recover=d/"interrupted"
            recover.mkdir(exist_ok=True)
            (recover/f"{time.time_ns()}.jsonl").write_text("\n".join(lines[step0:])+"\n")
            log.write_text("\n".join(lines[:step0])+("\n" if step0 else ""))
    else:
        obj=save("step_0",0)
        atomic_state(resume,obj|dict(optimizer=opt.state_dict(),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),resume_elapsed_s=elapsed()))
    torch.cuda.reset_peak_memory_stats()
    clock=cfg["full_clock"]
    for idx in range(step0,len(tape)):
        step=idx+1
        trainx.budget()
        t0=time.monotonic()
        rows=[samples[int(i)] for i in tape[idx]]
        x,y,p,s,swap=train79.unpack(rows)
        opt.zero_grad(set_to_none=True)
        a,b=(torch.cuda.Event(enable_timing=True) for _ in range(2))
        a.record()
        with torch.autocast("cuda",dtype=torch.bfloat16):
            val,parts=loss(model,x,y,p,s,swap)
        assert torch.isfinite(val)
        val.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        grads=None
        if step in (1,250,2000):
            grads={k:float(v.grad.float().norm()) for k,v in model.named_parameters()
                   if v.grad is not None and ("structure." in k or k.startswith("extra.") and k.endswith("attn.proj.weight"))}
            if arm in ("PRA","PRA-K2"): assert any(v>0 for k,v in grads.items() if "structure." in k)
        opt.step()
        b.record()
        b.synchronize()
        cu=a.elapsed_time(b)/1000
        nt=int(y.ne(-100).sum())
        aux=int(y[:,1:].ne(-100).sum()) if model.k==2 else 0
        totals["tokens"]+=nt
        totals["auxiliary_tokens"]+=aux
        totals["exposures"]+=len(rows)
        totals["gpu_event_s"]+=cu
        totals["step_wall_s"]+=time.monotonic()-t0
        trainx.line(log,dict(step=step,main_tokens=nt,auxiliary_tokens=aux,cuda_update_s=cu,
                   total_loss=float(val.detach()),main_loss=float(parts[0]),aux_loss=float(parts[1]) if aux else None,
                   clip_norm=float(norm),gradient_probe=grads,tape_index=idx,complete_training_clock_s=elapsed()))
        spent=elapsed()
        if not (d/"full120.json").exists() and clock-cfg["full_clock_tolerance_s"]<=spent<=clock:
            # Freeze the last update in the 120 s budget. Pause between this update and the boundary.
            obj=save("full120",step,validate=False)
            when=obj["statistics"]["complete_training_clock_s"]
            if spent<clock:
                delay=clock-elapsed()
                if delay>0: time.sleep(delay)
            dump(d/"full120_clock_receipt.json",dict(step=step,last_completed_s=spent,state_capture_clock_s=when,
                   training_deadline_s=clock,no_updates_in_final_remainder=True,scope="first held attempt with no interruption"))
            print("full120",arm,step,spent,flush=True)
        if step==tape_lock["step"]:
            assert totals["tokens"]==tape_lock["tokens"]==cfg["main_tokens"]
            save("tokens",step)
        if step in cfg["steps"]:
            obj=save(f"step_{step}",step)
            atomic_state(resume,obj|dict(optimizer=opt.state_dict(),cpu_rng=torch.get_rng_state(),
                                        cuda_rng=torch.cuda.get_rng_state(),resume_elapsed_s=elapsed()))
            print("TRAIN",cfg["seed"],arm,step,round(totals["gpu_event_s"],3),flush=True)
    dump(d/"done.json",dict(seed=cfg["seed"],arm=arm,step=len(tape),total_updates=len(tape),totals=totals,
         parameters=sum(p.numel() for p in model.parameters()),pointer_parameters=sum(p.numel() for n,p in model.named_parameters() if "structure." in n),
         head_parameters=sum(p.numel() for p in model.extra.parameters()),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
         peak_reserved_bytes=torch.cuda.max_memory_reserved(),physical_card=int(os.environ["P86_CARD"]),trace_sha256=sha(log),wall_s=time.monotonic()-started,
         equal_time_complete=(d/"full120_clock_receipt.json").exists(),resumed=step0>0))
    trainx.sample_gpu(f"{arm}:end")
