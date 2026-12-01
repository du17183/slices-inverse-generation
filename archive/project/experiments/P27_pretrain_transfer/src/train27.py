"""One-seed pilot, with identical supervised sequences and measured budget matching."""
import argparse
from collections import Counter,defaultdict
from contextlib import nullcontext
import math
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from io27 import DATA,EOS,HERE,PLAN,ROOT,digest,dump,read,rows,tab
from model27 import batch_pack,model,read_weight,save_weight,sequence_loss,set_arm,unset_condition

EPOCHS=PLAN["conditional_epochs"]
BATCH=PLAN["batch_size"]
DEVICE="cuda:0"
START=time.monotonic()


def resource(uuid,*,initial=False):
    proc_out=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid",
                 "--format=csv,noheader,nounits"],text=True).splitlines()
    outsiders=[]
    for line in proc_out:
        vals=[v.strip() for v in line.split(",")]
        if vals[0]==uuid and (initial or int(vals[1])!=os.getpid()):
            outsiders.append(vals[1])
    if outsiders:
        raise RuntimeError(f"External GPU conflict on {uuid}: {outsiders}")
    if time.monotonic()-START>=PLAN["max_pilot_gpu_seconds"]:
        raise TimeoutError("GPU pilot hard wall bound")


def batches(records,*,seed,epoch):
    shuffled=np.random.default_rng(np.random.SeedSequence([seed,epoch])).permutation(len(records)).tolist()
    for start in range(0,len(records),BATCH):
        yield [records[i] for i in shuffled[start:start+BATCH]]


def tensors(recs,stats):
    return [t.to(DEVICE) for t in batch_pack(recs,stats)]


def meter():
    torch.cuda.synchronize()
    return time.monotonic()


def region(length):
    return "short_<=120" if length<=120 else ("mid_121_240" if length<=240 else "long_>240")


@torch.no_grad()
def evaluate(m,records,stats,band_groups=None):
    m.eval()
    buckets=defaultdict(lambda:Counter(tokens=0,nll=0.,correct=0,eos_nll=0.,n=0))
    by=[]
    started=meter()
    mode=nullcontext() if stats is not None else unset_condition(m)
    with mode:
        for off in range(0,len(records),BATCH):
            chosen=records[off:off+BATCH]
            x,y,p,s,k,length=tensors(chosen,stats)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                z=m(x,prop=p,sym=s)[0]
            losses=F.cross_entropy(z.float().transpose(1,2),y,reduction="none")
            if not bool(torch.isfinite(losses[k]).all()):
                raise FloatingPointError("nonfinite validation CE")
            acc=((z.argmax(-1)==y)&k).sum(-1).tolist()
            nll=(losses*k).sum(-1).tolist()
            e=losses.gather(1,length[:,None]-1).flatten().tolist()
            for i,n in enumerate(length.tolist()):
                item=dict(group=chosen[i]["Group_ID"],tokens=n,nll=nll[i],correct=acc[i],eos_nll=e[i])
                keys=["all",region(n)]
                if band_groups is not None:
                    v=float(chosen[i]["Energy"])
                    keys.append("energy_"+("low" if v<-1.35 else ("core" if v<=-.65 else "high")))
                for tag in keys:
                    buckets[tag].update({k_:item[k_] for k_ in ("tokens","nll","correct","eos_nll")})
                    buckets[tag]["n"]+=1
                by.append(item)
    out={}
    for tag,v in buckets.items():
        out[tag]=dict(groups=v["n"],tokens=v["tokens"],nll=v["nll"]/v["tokens"],
                     ppl=math.exp(v["nll"]/v["tokens"]),accuracy=v["correct"]/v["tokens"],
                     eos_nll=v["eos_nll"]/v["n"])
    return out,by,meter()-started


class Training:
    def __init__(self,folder,arm,start_path,train,val,stats,seed,uuid):
        self.folder=folder
        folder.mkdir(parents=True)
        self.arm=arm
        self.m=model()
        self.m.load_state_dict(read_weight(start_path),strict=True)
        flags=set_arm(self.m,arm)
        self.m.to(DEVICE)
        self.opt=self.m.configure_optimizers(SimpleNamespace(learning_rate=PLAN["learning_rate"],
              weight_decay=PLAN["weight_decay"],betas=tuple(PLAN["betas"])))
        active=self.opt.param_groups
        for group in active:
            group["params"]=[p for p in group["params"] if p.requires_grad]
        self.start_sha=digest(start_path)
        self.parameters=sum(p.numel() for p in self.m.parameters() if p.requires_grad)
        self.train,self.val,self.stats,self.seed,self.uuid=train,val,stats,seed,uuid
        self.updates=self.tokens=self.examples=0
        self.train_secs=self.val_secs=0.
        self.log=(folder/"updates.jsonl").open("x",buffering=1)
        self.checks=[]
        self.last=None
        self.first_snapshot=dict(selected_params=flags,from_path=str(start_path.relative_to(HERE)),
                                 from_sha256=self.start_sha,arm=arm)
        self.train_epoch_tokens=sum(len(r["SLICES"].split())+1 for r in train)
        rng=seed if stats is not None else seed+10000
        torch.manual_seed(rng)
        torch.cuda.manual_seed(rng)
        self.log_seed=rng
        self.validate("initial")

    def validate(self,label):
        val,details,seconds=evaluate(self.m,self.val,self.stats,band_groups=self.stats)
        self.val_secs+=seconds
        self.last=details
        self.checks.append(dict(label=label,validation=val,seconds=seconds,updates=self.updates,tokens=self.tokens))
        print(self.arm,label,round(val["all"]["nll"],6),self.updates,flush=True)

    def consume(self,ordinal,stop_budget=None):
        weighted=0.
        tokens=acc=0
        ran=False
        with nullcontext() if self.stats is not None else unset_condition(self.m):
            for part in batches(self.train,seed=self.log_seed,epoch=ordinal):
                if self.updates%25==0:
                    resource(self.uuid)
                self.m.train()
                start=meter()
                x,y,p,s,k,length=tensors(part,self.stats)
                self.opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    z=self.m(x,prop=p,sym=s)[0]
                    loss=sequence_loss(z,y,k)
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(self.m.parameters(),PLAN["gradient_clip"],error_if_nonfinite=True)
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("nonfinite train loss")
                self.opt.step()
                # Both timing and metrics include a stream synchronization on every update.
                nt=int(length.sum())
                good=int(((z.detach().argmax(-1)==y)&k).sum())
                loss_value=float(loss)
                per=meter()-start
                self.train_secs+=per
                self.updates+=1
                self.tokens+=nt
                self.examples+=len(part)
                tokens+=nt
                weighted+=loss_value*nt
                acc+=good
                ran=True
                print_json(self.log,dict(update=self.updates,epoch=ordinal,tokens=nt,examples=len(part),
                                 loss=loss_value,accuracy=good/nt,gradient_norm=float(norm),seconds=per))
                if self.stats is None and self.updates in {170,339,509}:
                    self.validate(f"interim_{self.updates}")
                if stop_budget is not None and self.train_secs+self.val_secs>=stop_budget:
                    break
        if ran:
            self.checks.append(dict(label=f"train_epoch_{ordinal}",training=dict(tokens=tokens,nll=weighted/tokens,accuracy=acc/tokens)))
            self.validate(f"after_epoch_{ordinal}")
        return ran

    def receipt(self,weight_path,tag):
        save_weight(weight_path,self.m)
        tab(weight_path.parent/"validation_rows.csv",self.last)
        last_val=next(r["validation"] for r in reversed(self.checks) if "validation" in r)
        base_val=self.checks[0]["validation"]
        value=dict(**self.first_snapshot,seed=self.seed,trained_parameters=self.parameters,
                   tag=tag,weight_sha256=digest(weight_path),training_seconds=self.train_secs,
                   validation_seconds=self.val_secs,operating_seconds=self.train_secs+self.val_secs,
                   gpu_hours=(self.train_secs+self.val_secs)/3600,updates=self.updates,
                   exposure_tokens=self.tokens,exposure_examples=self.examples,
                   supervised_tokens=self.tokens if self.stats is not None else 0,
                   unsupervised_tokens=self.tokens if self.stats is None else 0,
                   valid_initial=base_val,valid_final=last_val,checkpoints=self.checks,
                   train_epoch_tokens=self.train_epoch_tokens,
                   peak_allocated_bytes=torch.cuda.max_memory_allocated())
        dump(weight_path.parent/"training.json",value)
        return value

    def close(self):
        self.log.close()
        self.opt.zero_grad(set_to_none=True)
        del self.m,self.opt
        torch.cuda.empty_cache()


def print_json(log,r):
    import json
    print(json.dumps(r,allow_nan=False),file=log)


def validated_assets():
    subprocess.run(["sha256sum","--quiet","-c","config/pilot.sha256"],cwd=HERE,check=True)
    subprocess.run(["sha256sum","--quiet","-c","config/execution.sha256"],cwd=HERE,check=True)
    inputs=read(DATA/"data_lock.json")
    assert all(digest(DATA/k)==v for k,v in inputs["manifest_sha256"].items())
    initial=read(DATA/"initialization_lock.json")
    start=HERE/initial["pristine_checkpoint"]
    assert digest(start)==initial["weight_sha256"] and initial["strict_roundtrip"]
    return inputs,start


def run(card,uuid,seed):
    assets,start=validated_assets()
    resource(uuid,initial=True)
    assert os.environ["CUDA_VISIBLE_DEVICES"]==uuid
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)=="NVIDIA H20"
    assert "GPU-"+str(torch.cuda.get_device_properties(0).uuid)==uuid
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    stage=HERE/"runs"/str(seed)
    stage.mkdir()
    dump(stage/"hardware.json",dict(card=card,gpu_uuid=uuid,seed=seed,torch=str(torch.__version__),
             pid=os.getpid(),started_local=time.strftime("%Y-%m-%dT%H:%M:%S%z")))
    t=Training(stage/"pretrain","pretrain",start,rows(DATA/"B_external_train.csv"),rows(DATA/"B_external_validation.csv"),None,seed,uuid)
    assert all(set(r)=={"Group_ID","Structure_ID","Material_ID","CIF_SHA256","SLICES"} for r in t.train+t.val)
    t.consume(1)
    assert t.tokens==t.train_epoch_tokens
    pre=stage/"pretrain/model.pt"
    pre_receipt=t.receipt(pre,"one_epoch")
    t.close()
    train,val=rows(DATA/"A_train.csv"),rows(DATA/"A_val.csv")
    receipt={}
    for arm in ("T1","T2","T3","T0"):
        torch.cuda.reset_peak_memory_stats()
        path=stage/arm
        t=Training(path,arm,start if arm=="T0" else pre,train,val,assets["normalization"],seed,uuid)
        for epoch in range(1,EPOCHS+1):
            t.consume(epoch)
        assert t.tokens==EPOCHS*t.train_epoch_tokens
        receipt[arm]=t.receipt(path/"model.pt","equal_supervised_tokens")
        if arm=="T0":
            equal_seconds=pre_receipt["operating_seconds"]+receipt["T1"]["operating_seconds"]
            for epoch in range(EPOCHS+1,PLAN["equal_compute_max_direct_epochs"]+1):
                if t.train_secs+t.val_secs>=equal_seconds:
                    break
                # Reserve the preceding validation time so the final comparison is within one
                # update plus validation timing variation of the measured target.
                recent=next(x["seconds"] for x in reversed(t.checks) if "validation" in x)
                t.consume(epoch,stop_budget=equal_seconds-recent)
                # When this epoch exhausted its budget before completing its last batch,
                # take the terminal snapshot even if measured validation was slightly faster.
                mark=t.checks[-2]
                if mark["training"]["tokens"]<t.train_epoch_tokens:
                    break
            eq=stage/"T0equal"
            eq.mkdir()
            receipt["T0equal"]=t.receipt(eq/"model.pt","matched_total_operating_wall")
            realised=receipt["T0equal"]["operating_seconds"]
            error=(realised-equal_seconds)/equal_seconds
            dump(stage/"equal_compute.json",dict(target_seconds=equal_seconds,direct_seconds=realised,
                  relative_error=error,matched=abs(error)<=PLAN["equal_compute_allowed_relative_gap"],
                  timing_scope="summed synchronized train updates and validation, excluding serialization, CPU dataset setup, and generation"))
        t.close()
    assert len({receipt[x]["supervised_tokens"] for x in ("T0","T1","T2","T3")})==1
    dump(stage/"training_complete.json",dict(wall_seconds=time.monotonic()-START,gpu_uuid=uuid))
    from generate27 import generate
    generate(stage,uuid,seed,assets["normalization"],resource)
    dump(stage/"gpu_complete.json",dict(wall_seconds=time.monotonic()-START,gpu_uuid=uuid))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--card",type=int,required=True)
    p.add_argument("--uuid",required=True)
    args=p.parse_args()
    run(args.card,args.uuid,PLAN["pilot_seed"])
