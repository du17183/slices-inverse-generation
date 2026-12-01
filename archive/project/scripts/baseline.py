"""Use the pinned, unmodified MatterGPT network and native Trainer and sampler."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import torch
from torch.utils.data import DataLoader, Subset

ROOT=Path(__file__).resolve().parents[1]
UPSTREAM=ROOT/"repositories/SLICES-v4.0.2/MatterGPT/1_train_generate"
sys.path.insert(0,str(UPSTREAM))
from dataset import SliceDataset
from model import MatterGPT, MatterGPTConfig
from trainer import Trainer, TrainerConfig
from utils import set_seed

CONFIG=json.loads((ROOT/"configs/development.json").read_text())
SPLIT=json.loads((ROOT/"data/splits/split_manifest_v2.json").read_text())


def dump(name,d):
    with Path(name).open("x") as f:
        json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")


def dataset(name,fields):
    with (ROOT/f"data/splits/{name}.csv").open() as f:
        rows=list(csv.DictReader(f))
    return SliceDataset(None,[r["SLICES"] for r in rows],SPLIT["vocab"],SPLIT["block_size"],
                        [[float(r[k]) for k in fields] for r in rows],[r["crystal_system"] for r in rows])


def quality(m,data,device,n_cols=None):
    out=dict(all_n=0,content_plus_eos_n=0,correct=0,content_correct=0,ce_sum=0.,content_ce_sum=0.)
    m.eval()
    with torch.inference_mode():
        for x,y,p,s in DataLoader(data,batch_size=16,shuffle=False):
            x,y,p,s=[a.to(device) for a in (x,y,p,s)]
            if n_cols is not None:
                x,y=x[:,:n_cols],y[:,:n_cols].contiguous()
            z,_,*_=m(x,y,p,s)
            truth=y==data.dataset.stoi["<"] if isinstance(data,Subset) else y==data.stoi["<"]
            keep=(truth.cumsum(dim=-1)-truth.to(torch.int)).eq(0)
            loss=torch.nn.functional.cross_entropy(z.transpose(1,2),y,reduction="none")
            equal=z.argmax(dim=-1)==y
            out["all_n"]+=y.numel()
            out["content_plus_eos_n"]+=int(keep.sum())
            out["correct"]+=int(equal.sum())
            out["content_correct"]+=int((equal&keep).sum())
            out["ce_sum"]+=float(loss.sum())
            out["content_ce_sum"]+=float(loss[keep].sum())
    for name,a,b,c in (("native","all_n","correct","ce_sum"),("content_eos","content_plus_eos_n","content_correct","content_ce_sum")):
        out[name+"_ce"]=out[c]/out[a]
        out[name+"_accuracy"]=out[b]/out[a]
        out[name+"_perplexity"]=math.exp(out[name+"_ce"])
    return out


def smoke_train(m,d,device,seed,epochs):
    # Use 64 short train-only examples; symbols, EOS and original targets stay intact.
    eligible=[i for i,line in enumerate(d.data) if len(line.strip().split(" "))<=100]
    rng=torch.Generator().manual_seed(seed)
    idx=[eligible[i] for i in torch.randperm(len(eligible),generator=rng)[:64].tolist()]
    assert len(idx)==64
    sub=Subset(d,idx)
    horizon=max(len(d.data[i].strip().split(" ")) for i in idx)+1
    start=quality(m,sub,device,horizon)
    opt=m.configure_optimizers(TrainerConfig(learning_rate=3.3e-4))
    steps=[]
    count=0
    for ep in range(epochs):
        m.train()
        for x,y,p,s in DataLoader(sub,batch_size=16,shuffle=True,generator=rng):
            x,y,p,s=[a.to(device) for a in (x,y,p,s)]
            x,y=x[:,:horizon],y[:,:horizon].contiguous()
            opt.zero_grad(set_to_none=True)
            _,loss,*_=m(x,y,p,s)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
            if not torch.isfinite(loss) or not torch.isfinite(norm):
                raise FloatingPointError(f"Nonfinite gradient or loss in step {count}")
            opt.step()
            steps.append({"step":count,"loss":float(loss.item()),"grad_norm":float(norm.item())})
            count+=1
    end=quality(m,sub,device,horizon)
    dump("overfit.json",dict(train_row_indices=idx,content_eos_horizon=horizon,steps=steps,
                            epochs=epochs,first=start,final=end,passed=end["content_eos_ce"]<.25 and end["content_eos_accuracy"]>=.9))
    if end["content_eos_ce"]>=.25 or end["content_eos_accuracy"]<.9:
        raise RuntimeError("64-sample overfit gate failed")
    torch.save(m.state_dict(),"baseline.pt")


def sample(m,d,args,info,device):
    spec=CONFIG["sampling"]
    system_codes=tuple(d.crystal_systems)
    target=CONFIG["objectives"][args.objective]["target"]
    start=time.monotonic()
    with Path("samples.jsonl").open("x",buffering=1) as f:
        for offset in range(0,spec["count"],spec["batch"]):
            n=min(spec["count"]-offset,spec["batch"])
            systems=[system_codes[(i+offset)%len(system_codes)] for i in range(n)]
            props=[target for _ in systems]
            if args.smoke:
                sub=json.loads(Path("overfit.json").read_text())["train_row_indices"]
                indices=[sub[(offset+i)%len(sub)] for i in range(n)]
                systems=[d.sym_list[i] for i in indices]
                props=[d.prop_list[i] for i in indices]
            rng_seed=2026112200+10000*list(CONFIG["objectives"]).index(args.objective)+100*args.seed+offset
            set_seed(rng_seed)
            bos=torch.full((n,1),d.stoi[">"],device=device,dtype=torch.long)
            p=torch.tensor(props,dtype=torch.float32,device=device)
            sym=torch.stack([d._encode_crystal_system(x) for x in systems]).to(device)
            with torch.inference_mode():
                tokens=m.sample(bos,m.get_block_size(),temperature=spec["temperature"],top_k=spec["top_k"],
                                top_p=spec["top_p"],do_sample=True,prop=p,sym=sym).cpu().tolist()
            for i,(row,system,condition) in enumerate(zip(tokens,systems,props)):
                contents=row
                end=contents.index(d.stoi["<"]) if d.stoi["<"] in contents else None
                graph=[t for t in contents if t!=d.stoi["<"]]
                words=[d.itos[t] for t in graph]
                proper=(d.stoi[">"] not in contents and end is not None and
                        all(t==d.stoi["<"] for t in contents[end+1:]))
                out=dict(candidate_id=offset+i,condition=dict(zip(CONFIG["objectives"][args.objective]["labels"],condition)),
                         target_system=system,rng_seed=rng_seed,index_in_batch=i,token_ids=row,first_eos=end,valid_envelope=proper,
                         slices=" ".join(words),slices_first_eos=" ".join(d.itos[t] for t in contents[:end]),content_tokens=len(graph))
                f.write(json.dumps(out)+"\n")
    elapsed=time.monotonic()-start
    info.update(generate_seconds=elapsed,count=spec["count"],samples_per_second=spec["count"]/elapsed)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--seed",required=True,type=int)
    p.add_argument("--objective",choices=CONFIG["objectives"],required=True)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--smoke-epochs",type=int,default=36)
    args=p.parse_args()
    assert (ROOT/"data/metadata/dataset_audit.json").is_file()
    assert os.environ["CUDA_VISIBLE_DEVICES"] in ("3","4")
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)=="NVIDIA H20"
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    settings=CONFIG["training"]
    fields=CONFIG["objectives"][args.objective]["labels"]
    train,val,test=[dataset(s,fields) for s in ("train","val","test")]
    params={k:settings[k] for k in ("n_layer","n_head","n_embd","sym_dim")}
    params.update(vocab_size=len(SPLIT["vocab"]),block_size=SPLIT["block_size"],num_props=len(fields))
    args.out.mkdir(parents=True)
    os.chdir(args.out)
    set_seed(args.seed)
    m=MatterGPT(MatterGPTConfig(**params)).to("cuda:0")
    prop=torch.zeros((1,len(fields)),device="cuda:0")
    sym=torch.eye(7,device="cuda:0")[:1]
    x=torch.tensor([[train.stoi[">"],1,2,3]],device="cuda:0")
    shifted=x.clone()
    shifted[0,3]=4
    m.eval()
    with torch.no_grad():
        a=m(x,prop=prop,sym=sym)[0]
        b=m(shifted,prop=prop,sym=sym)[0]
    max_diff=(a[:,:-1]-b[:,:-1]).abs().max().item()
    if max_diff!=0:
        raise RuntimeError(f"Future token changed earlier logits: {max_diff}")
    receipt=dict(seed=args.seed,objective=args.objective,smoke=args.smoke,params=params,
                 parameters=sum(t.numel() for t in m.parameters()),scope=CONFIG["scope"],
                 smoke_epochs=args.smoke_epochs if args.smoke else None,
                 gpu=os.environ["CUDA_VISIBLE_DEVICES"],gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),
                 torch=torch.__version__,causal_prefix_max_difference=max_diff,precision="FP32" if args.smoke else "native CUDA FP16 AMP")
    dump("config.yaml",dict(**receipt,configuration=CONFIG,
                            split_sha256=hashlib.sha256((ROOT/"data/splits/split_manifest_v2.json").read_bytes()).hexdigest()))
    dump("vocab.json",dict(stoi=train.stoi,itos=train.itos))
    started=time.monotonic()
    if args.smoke:
        smoke_train(m,train,"cuda:0",args.seed,args.smoke_epochs)
    else:
        conf=TrainerConfig(max_epochs=settings["epochs"],batch_size=settings["batch"],learning_rate=settings["learning_rate"],
                       lr_decay=True,warmup_tokens=.1*len(train)*params["block_size"],
                       final_tokens=settings["epochs"]*len(train)*params["block_size"],num_workers=0,
                       ckpt_path="baseline.pt",block_size=params["block_size"],generate=False)
        loop=Trainer(m,train,val,conf,train.stoi,train.itos)
        loop.train()
        receipt.update(train_ce=loop.train_losses,val_ce=loop.val_losses,best_val_ce=loop.best_val_loss,
                       best_epoch=int(min(range(len(loop.val_losses)),key=loop.val_losses.__getitem__))+1)
        if not all(math.isfinite(c) for c in loop.train_losses+loop.val_losses):
            raise RuntimeError("Nonfinite training curve")
    torch.cuda.synchronize()
    receipt["train_seconds"]=time.monotonic()-started
    m.load_state_dict(torch.load("baseline.pt",map_location="cpu",weights_only=True),strict=True)
    if not args.smoke:
        receipt["test"]=quality(m,test,"cuda:0")
    m.eval()
    sample(m,train,args,receipt,"cuda:0")
    receipt.update(peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                   peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,elapsed_seconds=time.monotonic()-started)
    dump("metrics.json",receipt)


if __name__=="__main__":
    main()
