"""Run independent single-seed serialization and property-CFG pilots."""
from collections import defaultdict,Counter
import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from io29 import *
from method29 import *
from model27 import save_weight
from generate27 import P16
from constraints import Grammar
from readout28 import decode_completion

DEVICE="cuda:0"
START=time.monotonic()
A_ARMS=("A0","A1","A2","A3")


def resource(uuid,first=False):
    s=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid",
        "--format=csv,noheader,nounits"],text=True)
    for r in s.splitlines():
        gu,pid=map(str.strip,r.split(","))
        if gu==uuid and (first or int(pid)!=os.getpid()):
            raise RuntimeError(f"External GPU process {pid} on {uuid}")
    if time.monotonic()-START>PLAN["cuda_hard_cap_s"]:
        raise TimeoutError("P29 GPU wall limit")


def now():
    torch.cuda.synchronize()
    return time.monotonic()


def gpu_pack(rec,stats):
    return [t.to(DEVICE) for t in batch_pack(rec,stats)]


@torch.no_grad()
def valid(m,null,mode,rr,st):
    before=now()
    m.eval()
    out=[]
    for i in range(0,len(rr),24):
        group=rr[i:i+24]
        x,y,p,s,k,l=gpu_pack(group,st)
        if mode=="conditional":
            z=m(x,prop=p,sym=s)[0]
        else:
            z=CachedModel(m,null,float(mode),uncached=True)(x,p,s)[0]
        loss=F.cross_entropy(z.float().transpose(1,2),y,reduction="none")
        a=(loss*k).sum(dim=1).tolist()
        acc=((z.argmax(-1)==y)&k).sum(-1).tolist()
        eos=loss.gather(1,l[:,None]-1).flatten().tolist()
        l_=l.tolist()
        for j,r in enumerate(group):
            out.append(dict(group=r["Group_ID"],targets=l_[j],loss=a[j],correct=acc[j],EOS_NLL=eos[j]))
    def section(info):
        n=sum(r["targets"] for r in info)
        e=sum(r["loss"] for r in info)/n
        return dict(groups=len(info),nll=e,ppl=math.exp(e),tokens=n,
            accuracy=sum(r["correct"] for r in info)/n,eos_nll=sum(r["EOS_NLL"] for r in info)/len(info))
    strata={}
    for key,group in (("le120",[r for r in out if r["targets"]<=120]),
                      ("121to240",[r for r in out if 120<r["targets"]<=240]),
                      ("gt240",[r for r in out if r["targets"]>240])):
        if group:
            strata[key]=section(group)
    return dict(all=section(out),strata=strata,seconds=now()-before),out


def null_snapshot(path,m,v):
    if v is not None:
        temp=path/"null.partial"
        torch.save(v.detach().cpu(),temp)
        temp.rename(path/"null.pt")
    save_weight(path/"model.pt",m)


def read_checkpoint(stage,arm):
    leaf=stage/arm
    receipt=read(leaf/"train.json")
    path=leaf/"model.pt"
    assert digest(path)==receipt["weight_sha"]
    net=model().to(DEVICE).eval()
    net.load_state_dict(read_weight(path),strict=True)
    null=read_weight(leaf/"null.pt").to(DEVICE) if receipt["p_drop"] else None
    if null is not None:
        assert digest(leaf/"null.pt")==receipt["null_sha"]
    return net,null,receipt


def train(arm,p_drop,stage,train,validation,st,uuid):
    resource(uuid)
    pc=read(DATA/"cpu_contract.json")
    weight=digest(INITIAL)
    assert weight==read(P27/"data_manifest/initialization_lock.json")["weight_sha256"]
    folder=stage/arm
    folder.mkdir()
    started=now()
    seed=SEED
    m=model()
    m.load_state_dict(read_weight(INITIAL),strict=True)
    m.to(DEVICE)
    null=blank_vector(m) if p_drop else None
    null_start=null.detach().clone() if p_drop else None
    if null is not None:
        before_null,unused=valid(m,null,0.,[model_input(r,r["canonical"]) for r in validation],st)
    else:
        before_null=None
    opt=m.configure_optimizers(SimpleNamespace(learning_rate=PLAN["learning_rate"],betas=(.9,.95),weight_decay=.1))
    if null is not None:
        opt.add_param_group({"params":[null],"weight_decay":0.})
    parameters=[*m.parameters(),*([null] if null is not None else [])]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng=np.random.default_rng(hash_seed(seed,"conditional-dropout"))
    counts=Counter()
    views=Counter()
    ex=nt=step=nd=dt=0
    timeline=[]
    seconds=0.
    vdata=[model_input(r,r["canonical"]) for r in validation]
    with (folder/"updates.jsonl").open("x",buffering=1) as track, (folder/"view_exposure.jsonl").open("x",buffering=1) as exposure:
        for epoch in range(PLAN["train_epochs"]):
            m.train()
            true_loss=0.
            epoch_tokens=0
            for ix in packed_indices(train,seed,epoch):
                if step%30==0:
                    resource(uuid)
                records=[train[i] for i in ix]
                selected=[choice(r,arm,seed,epoch) for r in records]
                values=[model_input(r,v) for r,v in zip(records,selected,strict=True)]
                mask=rng.random(len(values))<p_drop
                clock=now()
                x,y,p,s,k,l=gpu_pack(values,st)
                flags=torch.tensor(mask,device=DEVICE,dtype=torch.bool) if p_drop else None
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.bfloat16),null_entries(m,flags,null):
                    z=m(x,prop=p,sym=s)[0]
                    loss=sequence_loss(z,y,k)
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(parameters,PLAN["gradient_clip"],error_if_nonfinite=True)
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("training objective is not finite")
                opt.step()
                raw_count=int(k.sum())
                val=float(loss.detach())
                elapsed=now()-clock
                seconds+=elapsed
                step+=1
                nt+=raw_count
                ex+=len(values)
                nd+=int(mask.sum())
                if p_drop:
                    dt+=int((l*flags).sum())
                true_loss+=raw_count*val
                epoch_tokens+=raw_count
                for r,v,missing in zip(records,selected,mask,strict=True):
                    g=r["group"]
                    counts[g]+=1
                    views[g,v["id"]]+=1
                    exposure.write(json.dumps(dict(group=g,view=v["id"],epoch=epoch,update=step,null=bool(missing)))+"\n")
                track.write(json.dumps(dict(update=step,epoch=epoch,loss=val,real_targets=raw_count,seconds=elapsed,
                   grad_norm=float(norm),batch_n=len(values),masked_n=int(mask.sum())))+"\n")
            history,pts=valid(m,null,"conditional",vdata,st)
            timeline.append(dict(epoch=epoch+1,training_nll=true_loss/epoch_tokens,
                 total_tokens=nt,active_update_seconds=seconds,canonical_validation=history))
            print(arm,"epoch",epoch+1,round(history["all"]["nll"],6),"tokens",nt,flush=True)
    ref=pc["token_schedule"]["A0"]
    assert ex==ref["actual_group_exposures"] and nt==ref["tokens"] and step==ref["batches"]
    assert len(counts)==len(train) and all(v==PLAN["train_epochs"] for v in counts.values())
    if arm=="A3":
        for r in train:
            av=[views[r["group"],x["id"]] for x in [r["canonical"],*r["alternate"]]]
            assert max(av)-min(av)<=1
    csv_out(folder/"validation_canonical.csv",pts)
    extra=[r for r in validation if r["alternate"]]
    can_aux,rec=valid(m,null,"conditional",[model_input(r,r["canonical"]) for r in extra],st)
    keep_variants=[(r,v) for r in extra for v in r["alternate"]]
    aux_inputs=[dict(model_input(r,v),Group_ID=f"{r['group']}|{v['id']}") for r,v in keep_variants]
    aux,ar=valid(m,null,"conditional",aux_inputs,st)
    csv_out(folder/"validation_aux_canonical.csv",rec)
    csv_out(folder/"validation_alternate.csv",ar)
    summary={}
    if p_drop:
        for g in PLAN["gammas"]:
            out,fr=valid(m,null,g,vdata,st)
            summary[str(g)]=out
            csv_out(folder/f"validation_gamma_{g}.csv",fr)
        vdiff=float((null.detach()-null_start).norm())
        d=null.detach()-m.prop_nn.bias.detach()
        coeff=m.prop_nn.weight.detach()[:,0]
        residual=float((d-coeff*(coeff@d)/(coeff@coeff)).norm())
        assert nd>0 and dt>0 and vdiff>0 and residual>.01
        n_rec=dict(null_update_l2=vdiff,outside_any_scalar_projection_l2=residual,
                   initial_null_nll=before_null["all"]["nll"],final_null_nll=summary["0"]["all"]["nll"],
                   delta_null_nll=summary["0"]["all"]["nll"]-before_null["all"]["nll"])
    else:
        n_rec={}
    end=now()
    null_snapshot(folder,m,null)
    out=dict(arm=arm,seed=seed,initial_sha=weight,weight_sha=digest(folder/"model.pt"),p_drop=p_drop,
        null_sha=digest(folder/"null.pt") if p_drop else None,drop_rows=nd,drop_tokens=dt,
        null_training_contract=n_rec,num_groups=len(counts),exposure_examples=ex,true_tokens=nt,updates=step,
        distinct_views=sum(len({v for (g,v) in views if g==r["group"]}) for r in train),
        true_group_hist=dict(Counter(counts.values())),seconds_active_train=seconds,
        wall_s_with_validation=end-started,precision="fp32 parameters, BF16 autocast train",
        timeline=timeline,auxiliary=dict(canonical=can_aux,all_alternate_views=aux,groups=len(extra),views=len(keep_variants)),
        gamma_validation=summary)
    dump(folder/"train.json",out)
    del m,opt
    torch.cuda.empty_cache()


@torch.inference_mode()
def generation(stage,pilot,arms,uuid):
    g=Grammar(STOI)
    assert g.stoi==STOI and (P16.PLAN["t"],P16.PLAN["k"],P16.PLAN["p"])==(.9,50,.9)
    P16.p15.DEVICE=DEVICE
    log=[]
    timing=[]
    contracts=[]
    for model_arm,label,scale in arms:
        m,null,tr=read_checkpoint(stage,model_arm)
        a=torch.full((2,1),BOS,dtype=torch.long,device=DEVICE)
        torch_device_rng=torch.Generator(device=DEVICE).manual_seed(2900)
        xx=torch.cat((a,torch.randint(len(STOI),(2,18),generator=torch_device_rng,device=DEVICE)),dim=1)
        p=torch.tensor([[-.4],[.3]],device=DEVICE)
        s=torch.eye(7,device=DEVICE)[:2]
        z=CachedModel(m,null,scale,uncached=True)(xx,p,s)[0]
        cache=CachedModel(m,null,scale)
        zz=torch.cat([cache(xx[:,:i+1],p,s)[0] for i in range(xx.shape[1])],dim=1)
        d=float((z-zz).abs().max())
        assert d<1e-4
        # Exact endpoints verified on trained conditions, for full and incremental branches.
        if scale==1:
            direct=m(xx,prop=p,sym=s)[0]
            assert torch.equal(direct,z)
        if scale==0:
            with null_entries(m,torch.ones(len(xx),dtype=torch.bool,device=DEVICE),null):
                assert torch.equal(m(xx,prop=p,sym=s)[0],z)
        contracts.append(dict(model_arm=model_arm,label=label,gamma=scale,cache_abs=d,weight_sha=tr["weight_sha"]))
        for block in range(PLAN["generation_blocks"]):
            cases=[]
            for i in range(PLAN["generation_batch"]):
                index=block*PLAN["generation_batch"]+i
                cases.append(dict(candidate_id=index,condition={"formation_energy_per_atom":TARGET},
                                  target_system=SYSTEMS[index%len(SYSTEMS)]))
            norm=(TARGET-pilot["mean"])/pilot["sd"]
            derived=[dict(x,condition={"formation_energy_per_atom":norm}) for x in cases]
            for dec in (MODES if block%2==0 else MODES[::-1]):
                resource(uuid)
                rng=PLAN["sampling_seed"]+block
                wrap=CachedModel(m,null,scale)
                start=now()
                size,rec=P16.decode(wrap,g,derived,rng,dec)
                elapsed=now()-start
                for r,ids,obj in zip(cases,size,rec,strict=True):
                    sample=P16.p15.readout(r,g.itos,ids,dec,obj,rng)
                    body,ep,status=decode_completion(ids)
                    sample.update(slices=body or "",sample_id=f"P29:{label}:{dec}:{r['candidate_id']}",
                         model_arm=label,trained_arm=model_arm,gamma=scale,phase=block,decode_this=True,
                         readout_status=status,checkpoint_sha=tr["weight_sha"])
                    log.append(sample)
                timing.append(dict(label=label,model_arm=model_arm,gamma=scale,decoder=dec,block=block,
                     seconds=elapsed,physical_fw=wrap.physical_calls,logical_branch_rows=wrap.logical_row_calls,
                     torch_dtype=str(next(m.parameters()).dtype),requests=len(size)))
                print("P29_GEN",label,dec,block,len(size),round(elapsed,4),flush=True)
        del m
        torch.cuda.empty_cache()
    return log,timing,contracts


def main(uuid):
    assert read(DATA/"cpu_contract.json")["ready"]
    assert read(DATA/"eos_gate.json")["passed"]
    resource(uuid,first=True)
    assert os.environ["CUDA_VISIBLE_DEVICES"]==uuid
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)=="NVIDIA H20"
    assert "GPU-"+str(torch.cuda.get_device_properties(0).uuid)==uuid
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    train_rows=read(DATA/"train_views.json")
    val=read(DATA/"validation_views.json")
    st=read(P27/"data_manifest/data_lock.json")["normalization"]
    out=HERE/"runs"/str(SEED)
    out.mkdir()
    part={}
    for stage,arms in (("serialization",[(a,0.) for a in A_ARMS]),("cfg",[("G0",0.),("G1",PLAN["prop_dropout"])])):
        # Keep distinct training/generation boundaries even though inputs are identical.
        t=now()
        for arm,p_drop in arms:
            train(arm,p_drop,out,train_rows,val,st,uuid)
        choice_=[(a,a,1.) for a in A_ARMS] if stage=="serialization" else (
            [("G0","G0",1.)]+[("G1","G1" if g==1 else f"G2_g{g}",float(g)) for g in PLAN["gammas"]])
        log,timing,contracts=generation(out,st,choice_,uuid)
        dump(out/f"{stage}_raw_samples.json",log)
        csv_out(out/f"{stage}_generation_timing.csv",timing)
        dump(out/f"{stage}_generation_contract.json",contracts)
        part[stage]=dict(wall_s=now()-t,requests=len(log))
    assert sum(r["requests"] for r in part.values())==480
    dump(out/"gpu_receipt.json",dict(seed=SEED,uuid=uuid,torch=str(torch.__version__),total_wall_s=time.monotonic()-START,stages=part))
    print("GPU experiment complete",part,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--uuid",required=True)
    main(p.parse_args().uuid)
