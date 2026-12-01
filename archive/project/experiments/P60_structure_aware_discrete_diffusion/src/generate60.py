"""Fresh matched C2 requests and one-step-policy SLICES inpainting."""
import argparse
import csv
import os
import time
from contextlib import contextmanager

import torch

from common60 import EXP, HERE, dump, load, seed, sha, require_gpu
from data60 import BOS, EOS, G, PAD, VOCAB, MANIFEST
from edit60 import BANNED, choose, inspect_edit, replay
from mdlm60 import inpaint
from train60 import config_model, TARGET_MEAN, TARGET_SCALE, set_watchdog
from readout28 import decode_completion

CFG=load("configs/generation.json")
AR_SHA="255ba6b7ba3f53b73b5db9fbc19ef11fea4a2b3b129eef31a4ddbae8d65cd22c"


def create_rosters():
    with (MANIFEST/"A_val.csv").open() as f:
        source=list(csv.DictReader(f))
    occupied=set()
    for phase,n in (("smoke",CFG["smoke"]),("main",CFG["formal"])):
        selected=sorted(source,key=lambda r:seed("fixed roster",phase,r["Group_ID"]))
        selected=[r for r in selected if r["Group_ID"] not in occupied]
        rows=[]
        for i in range(n):
            r=selected[i//CFG["request_group_size"]]
            occupied.add(r["Group_ID"])
            rows.append(dict(candidate_id=i,request_id=f"P60-{phase}-{i:04d}",crystal_group=r["Group_ID"],
                             target_system=r["Crystal_System"].lower(),
                             condition={"formation_energy_per_atom":CFG["property_target"]}))
        dump(f"manifests/requests_{phase}.json",rows)


def consume_raw(arm,request,ids,block,phase,detail,forced_status=None):
    raw=list(ids)
    body,first,status=decode_completion(raw)
    legal=False
    phase_error=None
    if status=="OK":
        try:
            replay([BOS,*raw[:first+1]])
            legal=True
        except (ValueError,AssertionError,KeyError) as exc:
            phase_error=str(exc)
            if arm!="C0":
                status="C2_COMPLETE_REPLAY_FAIL"
    if forced_status is not None:
        status=forced_status
    return dict(**request,arm=arm,phase=phase,block=block,sample_id=f"{phase}:{arm}:{request['candidate_id']:04d}",
                checkpoint_sha=AR_SHA,token_ids=raw,slices=body or "",first_eos=first,
                readout_status=status,eos_prefix_legal=legal,error_at_replay=phase_error,
                dead_step=None,rng_seed=seed("reconstruction",phase,request["request_id"])%(2**31),
                decode_this=True,**detail)


def clock(call):
    before,after=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start=time.monotonic()
    before.record()
    output=call()
    after.record()
    after.synchronize()
    return output,dict(wall_s=time.monotonic()-start,device_span_s=before.elapsed_time(after)/1000)


def read_seq(row):
    if row["readout_status"]!="OK":
        raise ValueError(row["readout_status"])
    return [BOS,*row["token_ids"][:row["first_eos"]+1]]


def frozen_ar(base,chunk,phase,block,arm):
    import sample30
    from kv import KVDecoder
    rng=seed(phase,block,"independent" if arm=="B1" else "paired")%(2**32)
    dec="C0" if arm=="C0" else "C2"
    output,times=clock(lambda:sample30.decode(KVDecoder(base),G,chunk,rng,dec))
    raw,logs,internal=output
    rows=[]
    for req,ids,log in zip(chunk,raw,logs,strict=True):
        reason="CONSTRAINT_DEAD_END" if log["dead_step"] is not None else None
        rows.append(consume_raw(arm,req,ids,block,phase,
                    dict(action_rng=rng,latent_decode=dec,mask_cpu_s_per_block=internal["mask_cpu_s"]),reason))
    return rows,dict(**times,forward=internal["physical_steps"],slots=internal["calculated_row_tokens"],model="P46-M3")


@torch.inference_mode()
def ar_suffix(base,chunk,orig,phase,block):
    from kv import KVDecoder
    from mask30 import Masks, Prefix
    import sample30
    eligible=[]
    n=len(chunk)
    result=[None]*n
    for i,(req,original) in enumerate(zip(chunk,orig,strict=True)):
        try:
            x=read_seq(original)
            edges=[e for e in replay(x) if e[1]=="EDGE"]
            import math
            k=max(1,math.ceil(CFG["edit_fraction"]*len(edges)))
            cut=edges[-k][2]-1
            eligible.append((i,x[1:1+cut]))
        except (ValueError,AssertionError,IndexError):
            result[i]=consume_raw("B2",req,[EOS]*415,block,phase,{},"INITIAL_NOT_EDITABLE")
    if not eligible:
        return result,dict(wall_s=0,device_span_s=0,forward=0,slots=0,model="P46-M3")
    cu=[chunk[i] for i,_ in eligible]
    forced=[x for _,x in eligible]
    rng=seed(phase,block,"ar_suffix")%(2**32)
    sample30.p16.p15.set_seed(rng)
    x,pr,sym=sample30.p16.p15.inputs(cu,G)
    state=[Prefix(G) for _ in cu]
    mask=Masks(G)
    model=KVDecoder(base)
    counts=[]
    dead=[False]*len(cu)
    def run():
        seq=x
        for i in range(415):
            logits=model(seq,pr,sym)[0][:,-1,:]/CFG["temperature"]
            zeros=torch.zeros(logits.shape,dtype=torch.bool)
            for j,st in enumerate(state):
                valid=mask.allowed_ids(st,415-i)
                if not valid:
                    dead[j]=True
                zeros[j,list(valid or (EOS,))]=True
            logits=logits.masked_fill(~zeros.to(logits.device),-torch.inf)
            filtr=sample30.p16.p15.filtered(logits,CFG["top_k"],CFG["top_p"]).softmax(-1)
            new=torch.multinomial(filtr,1)
            words=new[:,0].tolist()
            for j,w in enumerate(words):
                if i<len(forced[j]):
                    words[j]=forced[j][i]
                state[j].append(VOCAB[words[j]])
            seq=torch.cat([seq,torch.tensor(words,device=seq.device)[:,None]],dim=1)
            counts.append(len(state))
            if all(s.phase=="ended" or err for s,err in zip(state,dead)):
                break
        return seq[:,1:].tolist()
    output,times=clock(run)
    for (j,pre),row,error in zip(eligible,output,dead):
        row=row+[EOS]*(415-len(row))
        assert row[:len(pre)]==pre
        result[j]=consume_raw("B2",chunk[j],row,block,phase,
                             dict(forced_prefix_tokens=len(pre),action_rng=rng),
                             "CONSTRAINT_DEAD_END" if error else None)
    return result,dict(**times,forward=len(counts),slots=sum(counts),model="P46-M3")


@torch.inference_mode()
def diffuse(m,chunk,initial,phase,block,diff_sha):
    masks={}
    initial_seq={}
    failures={}
    parse_t=time.monotonic()
    for req,orig in zip(chunk,initial,strict=True):
        j=req["candidate_id"]
        try:
            original=read_seq(orig)
            mask=choose(replay(original),seed(phase,req["request_id"],"mask"),CFG["edit_fraction"])
            if set(mask)!={"B3","B4","B5","B6"}:
                raise ValueError("Matched or connected control unavailable")
            initial_seq[j]=original
            masks[j]=mask
        except (ValueError,KeyError,AssertionError) as exc:
            failures[j]=str(exc)
    choose_seconds=time.monotonic()-parse_t
    device=next(m.parameters()).device
    length=max((len(x) for x in initial_seq.values()),default=0)
    outcomes={}
    rng_seed=seed(phase,block,"shared_diffusion")
    if length:
        x=torch.tensor([v+[PAD]*(length-len(v)) for v in initial_seq.values()],device=device)
        y=torch.full((len(x),),(CFG["property_target"]-TARGET_MEAN)/TARGET_SCALE,device=device)
    for arm in ("B3","B4","B5","B6"):
        receipt=dict(wall_s=0.,device_span_s=0.,forward=0,slots=0,model="P60-MDLM",selector_wall_s=choose_seconds)
        views={}
        if length:
            pos=torch.zeros_like(x,dtype=torch.bool)
            for i,j in enumerate(initial_seq):
                pos[i, list(masks[j][arm].slots)]=True
            def run():
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    return inpaint(m,x,pos,CFG["edit_steps"],torch.Generator(device=device).manual_seed(rng_seed),BANNED,y)
            outputs,elapsed=clock(run)
            receipt.update(**elapsed,forward=CFG["edit_steps"],slots=x.numel()*CFG["edit_steps"])
            views=dict(zip(initial_seq,outputs.tolist(),strict=True))
        rs=[]
        for req in chunk:
            j=req["candidate_id"]
            detail=dict(diffusion_sha=diff_sha,action_rng=rng_seed,edit_rounds=1,policy_mask_slots=[],policy_mask_events=[],
                        fixed_token_ok=None,edit_changed=None)
            if j not in views:
                result=consume_raw(arm,req,[EOS]*415,block,phase,detail,"PAIRED_EDITOR_INELIGIBLE")
                result["editor_failure"]=failures[j]
                rs.append(result)
                continue
            start=initial_seq[j]
            edited=views[j][:len(start)]
            selected=masks[j][arm]
            contract=all(a==b or i in selected.slots for i,(a,b) in enumerate(zip(start,edited,strict=True)))
            if not contract:
                raise RuntimeError(f"Hard immutable token violation {j}/{arm}")
            detail.update(policy_mask_slots=selected.slots,policy_mask_events=selected.event_ids,
                          fixed_token_ok=contract,edit_changed=start!=edited,
                          original_slots_count=len(start),diffusion_steps=CFG["edit_steps"])
            raw=edited[1:]+[EOS]*(416-len(edited))
            result=consume_raw(arm,req,raw,block,phase,detail)
            if result["readout_status"]=="OK":
                try:
                    inspect_edit(start,edited,selected)
                except (ValueError,AssertionError,KeyError) as exc:
                    result.update(readout_status="FIXED_EVENT_REPLAY_REJECT",editor_failure=str(exc))
            rs.append(result)
        outcomes[arm]=(rs,receipt)
    return outcomes


def execute(phase):
    require_gpu()
    set_watchdog()
    import sample30
    from arch46 import Replica
    from model27 import read_weight
    from data45 import START_SHA
    from kv import KVDecoder
    assert sha(HERE/"configs/generation.json")==load("manifests/generation_lock.json")["config"]
    assert sha(HERE/f"manifests/requests_{phase}.json")==load("manifests/generation_lock.json")[phase]
    assert torch.cuda.get_device_name(0)=="NVIDIA H20"
    weight=EXP/"P46_mtp_k2_replication/runs/seed_42/M3/step_2000/model.pt"
    assert sha(weight)==AR_SHA
    md=load("metrics/best_conditioned.json")
    diff_path=HERE/"checkpoints"/md["path"]
    assert sha(diff_path)==md["sha256"]
    d=config_model(torch.device("cuda:0")).eval()
    d.load_state_dict(torch.load(diff_path,weights_only=True,map_location="cuda:0"),strict=True)
    m=Replica("M3",42).eval()
    m.load_state_dict(read_weight(weight),strict=True)
    m.cuda()
    rows=load(f"manifests/requests_{phase}.json")
    assert not (HERE/"generation"/phase).exists()
    (HERE/"generation"/phase).mkdir()
    start=time.monotonic()
    print(dict(phase=phase,pid=os.getpid(),card=os.environ["P60_PHYSICAL_GPU"],count=len(rows)),flush=True)
    with torch.inference_mode(),m.deployment() as base:
        # Same immutable parent used in B0/1/2 and C0. Verify cache parity.
        x,p,s=sample30.p16.p15.inputs(rows[:2],G)
        r=torch.Generator(device=x.device).manual_seed(6018)
        x=torch.cat([x,torch.randint(PAD,(2,31),device=x.device,generator=r)],1)
        original=base(x,prop=p,sym=s)[0]
        cached=KVDecoder(base)
        approx=torch.cat([cached(x[:,:i+1],p,s)[0] for i in range(x.shape[1])],1)
        parity=float((original-approx).abs().max())
        assert parity<=1e-4,parity
        for off in range(0,len(rows),CFG["batch"]):
            if (HERE/"STOP").exists():
                raise RuntimeError("Manual P60 stop")
            chunk=rows[off:off+CFG["batch"]]
            block=off//CFG["batch"]
            b0=frozen_ar(base,chunk,phase,block,"B0")
            acts={"B0":b0}
            if block%2:
                acts.update(diffuse(d,chunk,b0[0],phase,block,md["sha256"]))
            acts["B1"]=frozen_ar(base,chunk,phase,block,"B1")
            acts["B2"]=ar_suffix(base,chunk,b0[0],phase,block)
            if not block%2:
                acts.update(diffuse(d,chunk,b0[0],phase,block,md["sha256"]))
            acts["C0"]=frozen_ar(base,chunk,phase,block,"C0")
            dump(f"generation/{phase}/block_{block:03d}.json",acts)
            print(block,{k:[len(v[0]),sum(x["readout_status"]=="OK" for x in v[0]),round(v[1]["wall_s"],3)]
                         for k,v in acts.items()},flush=True)
    # Optional original non-MTP reference is on separate shared exploratory rows.
    original_reference=None
    if phase=="main":
        m0=Replica("M0",42).eval().cuda()
        with torch.inference_mode(),m0.deployment() as legacy:
            legacy_rows=rows[:CFG["batch"]]
            raw,receipt=frozen_ar(legacy,legacy_rows,phase,0,"B0")
            for rec in raw:
                rec.update(checkpoint_sha=START_SHA,arm="M0_C2",sample_id=rec["sample_id"].replace(":B0:",":M0_C2:"))
            original_reference=receipt
            dump("generation/main/reference_m0.json",{"M0_C2":[raw,receipt]})
    dump(f"metrics/{phase}_generation.json",dict(status="PASS",requests=len(rows),kv_max_abs=parity,
        weights=dict(ar=AR_SHA,diff=md["sha256"]),elapsed_s=time.monotonic()-start,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        original_reference=original_reference))
    

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("roster","smoke","main"))
    action=p.parse_args().phase
    create_rosters() if action=="roster" else execute(action)
