"""Three ordinary MatterGPT checkpoints with matched batch and loss budgets."""
import argparse
from collections import defaultdict
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import time

import torch
from torch.nn import functional as F

from data44 import *
from gpu44 import Resource
from model27 import model, read_weight, save_weight, unset_condition


def amp():
    return torch.autocast("cuda",dtype=torch.bfloat16)


def clock():
    torch.cuda.synchronize()
    return time.monotonic()


def weighted_stats(items):
    total=sum(r["tokens"] for r in items)
    edges=sum(r["complete_edge_n"] for r in items)
    return dict(groups=len(items),tokens=total,nll=sum(r["nll"] for r in items)/total,
                accuracy=sum(r["correct"] for r in items)/total,complete_edge_n=edges,
                complete_edge_exact=sum(r["complete_edge_correct"] for r in items)/edges if edges else None)


@torch.inference_mode()
def evaluate(m,records,kind,resource,where):
    started=clock()
    all_views={}
    m.eval()
    with unset_condition(m) if kind=="B" else nullcontext():
        for view_kind in ARMS if kind=="B" else ("conditional_mle",):
            out=[]
            for i in range(0,len(records),PLAN["batch"]):
                recs=records[i:i+PLAN["batch"]]
                if i%(PLAN["batch"]*20)==0:
                    resource.check()
                x,y,p,s,length,edges=batch(recs,view_kind,0,full=True) if kind=="B" else conditional(recs)
                x,y,p,s=(v.cuda() for v in (x,y,p,s))
                with amp():
                    z=m(x,prop=p,sym=s)[0]
                loss=F.cross_entropy(z.float().transpose(1,2),y,ignore_index=-100,reduction="none")
                if not bool(torch.isfinite(loss).all()):
                    raise FloatingPointError("Nonfinite validation loss")
                match=((z.argmax(-1)==y)&(y!=-100)).cpu()
                sums=loss.sum(-1).tolist()
                nt=(y!=-100).sum(-1).tolist()
                eoss=loss[torch.arange(len(length),device=x.device),torch.tensor(length,device=x.device)-1].tolist()
                for j,r in enumerate(recs):
                    ed=edges[j] if kind=="B" else []
                    out.append(dict(group=r.group if kind=="B" else r["Group_ID"],length=length[j],
                       nll=sums[j],tokens=nt[j],correct=int(match[j].sum()),
                       complete_edge_n=len(ed),complete_edge_correct=sum(bool(match[j,a:b].all()) for a,b in ed),
                       eos_nll=eoss[j] if view_kind in ("M0","conditional_mle") else None))
            all_views[view_kind]=weighted_stats(out)
            dump(where/f"{view_kind}_rows.json",out)
    data={"views":all_views,"seconds":clock()-started}
    dump(where/"validation.json",data)
    return data


def append(file,row):
    print(json.dumps(row,allow_nan=False),file=file,flush=True)


def make_optim(m):
    k=PLAN
    return m.configure_optimizers(SimpleNamespace(learning_rate=k["learning_rate"],weight_decay=k["weight_decay"],
                                                    betas=tuple(k["betas"])))


def train_phase(m,arm,phase,resource,root,train,val):
    k=PLAN
    optim=make_optim(m)
    updates=0
    all_epochs=[]
    seconds=0.
    examples=0
    total={x:0 for x in ("input_tokens","target_tokens","masked_tokens","event_tokens","padding_tokens","effective_supervised_tokens")}
    epochs=k["pretrain_epochs"] if phase=="B" else k["finetune_epochs"]
    K=k["benchmark_updates"]
    torch.manual_seed(SEED+(10000 if phase=="B" else 0))
    torch.cuda.manual_seed(SEED+(10000 if phase=="B" else 0))
    for epoch in range(0,epochs+1):
        mark=root/f"validation_{epoch}"
        mark.mkdir()
        if epoch:
            t_phase=time.monotonic()
            sums=defaultdict(float)
            m.train()
            with (root/f"epoch_{epoch}.jsonl").open("x",buffering=1) as log:
                with unset_condition(m) if phase=="B" else nullcontext():
                    for rows in shuffled(train,phase,epoch):
                        if updates%25==0:
                            print(phase,arm,epoch,updates,"worked",flush=True)
                            resource.check()
                        ts=clock()
                        xb,yb,pb,sb,l,_=batch(rows,arm,epoch) if phase=="B" else conditional(rows)
                        nt=int((yb!=-100).sum())
                        input_nt=sum(l)
                        K_here=sum(r.k for r in rows) if phase=="B" else input_nt
                        assert nt==K_here and nt>0
                        pad=xb.numel()-input_nt
                        x,y,p,s=(v.cuda() for v in (xb,yb,pb,sb))
                        load_done=clock()
                        optim.zero_grad(set_to_none=True)
                        with amp():
                            z=m(x,prop=p,sym=s)[0]
                            loss=F.cross_entropy(z.float().reshape(-1,z.shape[-1]),y.flatten(),ignore_index=-100)
                        fw=clock()
                        if not bool(torch.isfinite(loss)):
                            raise FloatingPointError("Nonfinite train loss")
                        loss.backward()
                        bwd=clock()
                        norm=torch.nn.utils.clip_grad_norm_(m.parameters(),k["gradient_clip"],error_if_nonfinite=True)
                        optim.step()
                        opt_end=clock()
                        updates+=1
                        examples+=len(rows)
                        wall=opt_end-ts
                        event_nt=nt if phase=="B" and arm=="M2" else 0
                        clocks=dict(load_s=load_done-ts,forward_s=fw-load_done,backward_s=bwd-fw,optimizer_s=opt_end-bwd,
                                    active_step_s=wall)
                        meters=dict(input_tokens=input_nt,target_tokens=input_nt,masked_tokens=nt if phase=="B" and arm!="M0" else 0,
                                event_tokens=event_nt,padding_tokens=pad,effective_supervised_tokens=nt)
                        for key,value in meters.items():
                            total[key]+=value
                            sums[key]+=value
                        sums["nll_sum"]+=float(loss)*nt
                        for key,value in clocks.items():
                            sums[key]+=value
                        seconds+=wall
                        append(log,dict(epoch=epoch,update=updates,n=len(rows),loss=float(loss),**meters,**clocks,
                                   gradient_norm=float(norm),learning_rate=optim.param_groups[0]["lr"],
                                   max_memory_allocated=torch.cuda.max_memory_allocated(),gpu=resource.last))
                        if phase=="B" and updates==K:
                            rest_arms=len(ARMS)-ARMS.index(arm)
                            per=seconds/updates
                            total_updates=math.ceil(len(train)/k["batch"])*epochs+math.ceil(1847/k["batch"])*k["finetune_epochs"]
                            prediction=(rest_arms*total_updates-updates)*per*1.25+k["benchmark_projection_reserve_seconds"]
                            dump(root/"benchmark.json",dict(updates=updates,mean_step_s=per,
                                      projected_additional_seconds=prediction,elapsed_s=resource.elapsed(),
                                      cap_s=k["held_seconds_cap"],remaining_arms_inclusive=rest_arms))
                            if prediction+resource.elapsed()>k["held_seconds_cap"]:
                                raise TimeoutError("Short benchmark projected to exceed frozen GPU budget")
            sums["epoch_wall_s"]=time.monotonic()-t_phase
            sums["train_nll"]=sums["nll_sum"]/sums["effective_supervised_tokens"]
        result=evaluate(m,val,phase,resource,mark)
        all_epochs.append(dict(epoch=epoch,validation=result,training=dict(sums) if epoch else None))
        print(phase,arm,"eval",epoch,{a:round(z["nll"],6) for a,z in result["views"].items()},flush=True)
    live=dict(phase=phase,arm=arm,epochs=epochs,updates=updates,examples=examples,**total,
              step_s=seconds,validation_s=sum(r["validation"]["seconds"] for r in all_epochs),
              all_epochs=all_epochs,peak_memory_allocated=torch.cuda.max_memory_allocated(),
              peak_memory_reserved=torch.cuda.max_memory_reserved(),start_weight_sha=INIT_LOCK["weight_sha256"])
    path=root/"model.pt"
    save_weight(path,m)
    state_file=root/"optimizer.pt"
    torch.save(optim.state_dict(),state_file.with_suffix(".partial"))
    state_file.with_suffix(".partial").rename(state_file)
    live.update(model_sha=sha(path),optimizer_sha=sha(state_file))
    dump(root/"training.json",live)
    return live


def main(arm):
    guard=Resource()
    guard.check(require_empty=True)
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==guard.uuid
    assert torch.cuda.device_count()==1
    properties=torch.cuda.get_device_properties(0)
    assert properties.name=="NVIDIA H20" and str(properties.uuid).removeprefix("GPU-")==guard.uuid.removeprefix("GPU-")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    assert sha(INIT)==INIT_LOCK["weight_sha256"]
    root=HERE/"runs"/arm
    root.mkdir()
    started=time.time()
    store_start=guard.elapsed()
    try:
        m=model()
        weights=read_weight(INIT)
        m.load_state_dict(weights,strict=True)
        del weights
        m.to("cuda")
        a=root/"pretrain"
        b=root/"conditional"
        a.mkdir()
        b.mkdir()
        base=train_phase(m,arm,"B",guard,a,list(external("B_external_train")),list(external("B_external_validation")))
        assert base["effective_supervised_tokens"]==463578*PLAN["pretrain_epochs"]
        active=train_phase(m,arm,"A",guard,b,condition_data("A_train"),condition_data("A_val"))
        assert active["effective_supervised_tokens"]==267455*PLAN["finetune_epochs"]
        guard.check()
        dump(root/"train_complete.json",dict(arm=arm,seed=SEED,gpu_uuid=guard.uuid,
          train_started=started,elapsed_s=time.time()-started,cumulative_before=store_start,cumulative_after=guard.elapsed(),
          weight_sha=active["model_sha"],torch=str(torch.__version__),compile_cuda=torch.version.cuda,
          capability=torch.cuda.get_device_capability(0),pid=os.getpid()))
    except BaseException as e:
        dump(root/"training_failure.json",dict(arm=arm,failure=repr(e),elapsed_s=time.time()-started,cumulative_s=guard.elapsed()))
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm",choices=ARMS)
    main(p.parse_args().arm)
