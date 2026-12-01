"""Preserve A0/A1/A2 objectives and feed only auxiliary masks into A3–A6."""
import json
import os
import time

import numpy as np
import torch
from torch.nn import functional as F

from architecture86 import build, aux_metrics, extra_names, training_stage
from common88 import *
from data45 import START_SHA
from masks88 import candidates, covered_events, role_counts
from mtp45 import ce
import core82
import train79
import train82
import trainx

D = ROOT/"manifests"
WIDTH = 415
TOTAL = CFG["updates"]

def target_tensor(y,offset):
    return F.pad(y[:,offset-1:],(0,offset-1),value=-100)

def explicit_loss(model,x,y,p,s,mask):
    z,_,h=model(x,p,s,return_hidden=True)
    main=ce(z,y)
    parts=[]
    for offset,head,use in zip((2,3),model.extra,mask,strict=True):
        labels=target_tensor(y,offset)
        if bool(use.any()):
            parts.append(.5*ce(head(h),labels.masked_fill(~use,-100)))
    val=sum(parts) if parts else main.new_zeros(())
    return main+val,(main,val),int(mask.sum())

def gradient(loss,parameter):
    if not loss.requires_grad:
        return None
    g,=torch.autograd.grad(loss,parameter,retain_graph=True,allow_unused=True)
    return float(g.detach().float().norm()) if g is not None else None

def rich_diagnostics(main,parts,outputs,model,y,mask,roles):
    parameter=model.base.ln_f.weight
    role_map={}
    for i,(offset,z) in outputs.items():
        targets=target_tensor(y,offset)
        use=mask[i]
        assert int(use.sum())>0
        nll=ce(z,targets.masked_fill(~use,-100))
        g=gradient(nll,parameter)
        unreduced=F.cross_entropy(z.detach().float().transpose(1,2),targets.masked_fill(~use,-100),ignore_index=-100,reduction="none")
        v=unreduced[use].cpu().numpy()
        labels=roles[i][use.cpu().numpy()]
        by_role={name:dict(n=int((labels==j).sum()),mean=float(v[labels==j].mean()))
                 for j,name in enumerate(ROLES) if np.any(labels==j)}
        role_map[str(offset)]=dict(loss=float(nll.detach()),gradient_at_final_layer_norm=g,by_actual_target_role=by_role)
    return dict(main_gradient_at_final_layer_norm=gradient(main,parameter),auxiliary_by_span=role_map)

def step(model,opt,rows,arm,use,roles,rich,warm):
    clock=time.perf_counter()
    x,y,p,s,swap=train79.unpack(rows)
    opt.zero_grad(set_to_none=True)
    a,b=(torch.cuda.Event(enable_timing=True) for _ in range(2))
    mask=torch.from_numpy(use).cuda()
    hooks=[]
    outputs={}
    if rich:
        if arm=="K2":
            counts=[]
            def k2_head(_,a,z):
                counts.append(z)
                if len(counts)==2:
                    outputs[0]=(2,z)
            hooks.append(model.base.head.register_forward_hook(k2_head))
        elif arm!="MLE":
            def capture(index):
                def save(_,a,z):
                    outputs[index]=(index+2,z)
                return save
            for i,head in enumerate(model.extra):
                hooks.append(head.register_forward_hook(capture(i)))
    try:
        a.record()
        with torch.autocast("cuda",dtype=torch.bfloat16):
            if arm in ARMS[:3] or warm:
                total,parts,extra=aux_metrics(model,x,y,p,s,swap)
            else:
                total,parts,extra=explicit_loss(model,x,y,p,s,mask)
        assert extra==int(use.sum()), (arm,extra,int(use.sum()))
        if arm=="AdaMTP" and not warm:
            depth=model.current_depths
            for i,offset in enumerate((2,3)):
                effective=target_tensor(y,offset).ne(-100)&depth.ge(offset)
                assert torch.equal(effective,mask[i])
        assert torch.isfinite(total)
        diag=rich_diagnostics(parts[0],parts,outputs,model,y,mask,roles) if rich else None
        total.backward()
        norm=torch.nn.utils.clip_grad_norm_([v for v in model.parameters() if v.requires_grad],1,error_if_nonfinite=True)
        opt.step()
        b.record()
        b.synchronize()
    finally:
        for h in hooks:
            h.remove()
    return dict(total=float(total.detach()),generation=float(parts[0].detach()),
                auxiliary=float(sum(k.detach() for k in parts[1:])) if len(parts)>1 else None,
                grad_norm=float(norm),cuda_s=a.elapsed_time(b)/1000,update_wall_s=time.perf_counter()-clock,
                tokens=int(y.ne(-100).sum()),auxiliary_tokens=extra,detail=diag,forward_calls=1,update_backward_calls=1)

def atomic_save(file,obj):
    temp=file.with_suffix(".partial")
    torch.save(obj,temp)
    temp.replace(file)

def trace(mmap,k,use):
    expanded=np.zeros((2,32,WIDTH),bool)
    expanded[:,:,:use.shape[-1]]=use
    mmap[k]=np.packbits(expanded,axis=-1,bitorder="little")

def run(arm):
    assert arm in ARMS and int(os.environ["P86_CARD"])==CARDS[arm]
    lock=read(ROOT/"configs/compute_lock.json")
    verify(D/"protocol.sha256")
    verify(D/"data_freeze.sha256")
    verify(D/"training_source.sha256")
    if arm in ARMS[3:]:
        verify(D/"A2_trace_freeze.sha256")
        freeze_path=D/f"P88_mask_plan_{arm}.sha256"
        verify(freeze_path)
    core82.OUT=ROOT
    samples=core82.rows(20000)
    tape,tape_lock=core82.tape(20000,SEED)
    assert tape_lock["tape_sha256"]==lock["tape_sha256"]
    v=read(Path(read(D/"input_identity.json")["validation_path"]))
    metadata=np.load(D/"P88_event_arrays.npz",allow_pickle=False)
    rr=metadata["roles"]
    events=metadata["event_ids"]
    good=metadata["valid"]
    assert arm!="StructureAware" or good.all()
    historical=np.load(D/"adam_depths.npy",mmap_mode="r",allow_pickle=False)
    packed_plan=None
    if arm in ARMS[3:]:
        packed_plan=np.load(D/f"P88_mask_plan_{arm}.npy",mmap_mode="r",allow_pickle=False)
        assert packed_plan.shape==(TOTAL,2,32,52)
    is_ada=arm in ARMS[2:]
    warm_steps=WARM if is_ada else 0
    end=TOTAL-warm_steps
    trainx.OUT=ROOT
    trainx.bind()
    trainx.sample_gpu(f"{arm}:start")
    train82.seed(SEED)
    torch.set_num_threads(1)
    model=build("AdaMTP" if is_ada else arm).cuda().train()
    opt=train79.opt_for(model)
    train82.seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    r=ROOT/"training"/arm
    r.mkdir(parents=True,exist_ok=True)
    assert not (r/"done.json").exists()
    receipt=r/"mask_actual_packed.npy"
    trace_mmap=np.lib.format.open_memmap(receipt,mode="r+" if receipt.exists() else "w+",shape=(TOTAL,2,32,52),dtype=np.uint8)
    log=r/"updates.jsonl"
    begin=time.monotonic()
    prev_updates=0
    totals=dict(tokens=0,auxiliary_tokens=0,exposures=0,gpu_event_s=0.,step_wall_s=0.)
    resume=r/"resume.pt"

    def snapshot(joint,physical):
        valid=train82.validate(model,v)
        record=dict(step=joint,physical_updates=physical,totals=totals.copy(),validation=valid,lease_elapsed_s=time.time()-float(os.environ["P88_LEASE_START_EPOCH"]))
        obj=dict(model=model.state_dict(),arm=arm,step=joint,seed=SEED,source_sha256=START_SHA,statistics=record)
        atomic_save(r/f"step_{joint}.pt",obj)
        dump(r/f"step_{joint}.json",record)
        trace_mmap.flush()
        atomic_save(resume,obj|dict(optimizer=opt.state_dict(),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()))

    if resume.exists():
        old=torch.load(resume,map_location="cpu",weights_only=True)
        assert (old["seed"],old["arm"],old["source_sha256"])==(SEED,arm,START_SHA)
        model.load_state_dict(old["model"],strict=True)
        opt.load_state_dict(old["optimizer"])
        torch.set_rng_state(old["cpu_rng"])
        torch.cuda.set_rng_state(old["cuda_rng"])
        prev_updates=old["statistics"]["physical_updates"]
        totals=old["statistics"]["totals"]
        del old
        if log.exists():
            lines=log.read_text().splitlines()
            assert len(lines)>=prev_updates
            if len(lines)>prev_updates:
                orphan=r/"interrupted"/str(time.time_ns())
                orphan.mkdir(parents=True)
                (orphan/"updates_tail.jsonl").write_text("\n".join(lines[prev_updates:])+"\n")
                log.write_text("\n".join(lines[:prev_updates])+("\n" if prev_updates else ""))
    elif not is_ada:
        snapshot(0,0)
    elif log.exists() and log.stat().st_size:
        orphan=r/"interrupted"/str(time.time_ns())
        orphan.mkdir(parents=True)
        log.rename(orphan/"prewarm_updates.jsonl")

    for physical in range(prev_updates+1,TOTAL+1):
        trainx.budget()
        warm=physical<=warm_steps
        joint=physical-warm_steps
        tape_position=(physical if warm else joint)-1
        indices=tape[tape_position]
        batch=[samples[int(j)] for j in indices]
        width=max(len(q["ids"])-1 for q in batch)
        lengths=[len(q["ids"])-1 for q in batch]
        role=rr[indices,:width]
        e=events[indices,:width]
        targets,eligibility=candidates(role)
        model.warm_only=warm
        model.train(not warm)
        if warm:
            use=eligibility.copy()
            training_stage(model,physical,warm_steps)
        elif arm=="AdaMTP":
            depth=historical[indices,:width]
            use=eligibility & (depth[None,:,:]>=np.array([2,3])[:,None,None])
            training_stage(model,joint,end,torch.from_numpy(np.asarray(depth,dtype=np.int64)).cuda())
        elif arm=="K2":
            use=eligibility.copy()
            use[1]=False
        elif arm=="MLE":
            use=np.zeros_like(eligibility)
        else:
            use=np.unpackbits(packed_plan[physical-1],axis=-1,count=WIDTH,bitorder="little")[:,:,:width].astype(bool)
            assert not np.any(use&~eligibility)
        if packed_plan is not None and warm:
            actual=np.unpackbits(packed_plan[physical-1],axis=-1,count=WIDTH,bitorder="little")[:,:,:width]
            assert np.array_equal(use,actual)
        rich=(not warm and joint in (250,1000,end))
        record=step(model,opt,batch,arm,use,targets,rich,warm)
        assert record["tokens"]==sum(lengths)
        trace(trace_mmap,physical-1,use)
        actual_count=use.sum(axis=(1,2)).tolist()
        record.update(physical_update=physical,step=joint if not warm else 0,stage="warm" if warm else "joint",
                      tape_position=tape_position,main_active_tokens=0 if warm else record["tokens"],span_counts=actual_count,
                      role_counts=role_counts(use,targets).tolist(),
                      edge_event_hist=covered_events(use,e,role) if good[indices].all() else None)
        for a,k in (("tokens","main_active_tokens"),("auxiliary_tokens","auxiliary_tokens"),("gpu_event_s","cuda_s"),("step_wall_s","update_wall_s")):
            totals[a]+=record[k]
        if not warm:
            totals["exposures"]+=len(batch)
        trainx.line(log,record)
        if (warm and physical==warm_steps) or (not warm and (joint in CFG["joint_save_steps"] or joint==end)):
            snapshot(max(0,joint),physical)
            trainx.sample_gpu(f"{arm}:{physical}")
            print("TRAIN",arm,physical,joint,round(totals["gpu_event_s"],3),flush=True)
    final=read(r/f"step_{end}.json")
    assert final["physical_updates"]==TOTAL and final["totals"]==totals
    trace_mmap.flush()
    p=dict(method=arm,seed=SEED,step=end,total_updates=TOTAL,warm_steps=warm_steps,totals=totals,
           parameters=sum(p.numel() for p in model.parameters()),new_parameters=sum(p.numel() for n,p in model.named_parameters() if n in extra_names(model)),
           peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
           attempt_wall_s=time.monotonic()-begin,physical_card=int(os.environ["P86_CARD"]),
           mask_sha256=sha(receipt),trace_sha256=sha(log))
    dump(r/"done.json",p)
    trainx.sample_gpu(f"{arm}:end")
