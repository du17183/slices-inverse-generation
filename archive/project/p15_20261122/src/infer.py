"""Fixed-checkpoint replay, sampling contrasts and teacher-forced diagnostics."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import torch
from torch.nn.functional import log_softmax, softmax

from audit import P14, P15, read_jsonl
from constraints import Grammar, State

SRC=P14/"repositories/SLICES-v4.0.2/MatterGPT/1_train_generate"
sys.path.insert(0,str(SRC))
from model import MatterGPT, MatterGPTConfig
from utils import set_seed

CFG=json.loads((P15/"configs/pilot.json").read_text())
SYSTEMS=("triclinic","monoclinic","orthorhombic","tetragonal","trigonal","hexagonal","cubic")
DEVICE="cuda:0"


def filtered(logits,k,p):
    z=logits.clone()
    k=min(k,z.size(-1))
    if k:
        z[z<torch.topk(z,k)[0][...,-1,None]]=float("-inf")
    if p:
        vals,idx=torch.sort(z,descending=True)
        remove=torch.cumsum(softmax(vals,dim=-1),dim=-1)>p
        remove[...,1:]=remove[...,:-1].clone()
        remove[...,0]=0
        z[remove.scatter(dim=1,index=idx,src=remove)]=float("-inf")
    return z


def load_run(run):
    source=P14/"experiments"/run
    b=source/"baseline.pt"
    with b.open("rb") as f:
        digest=hashlib.sha256()
        for j in iter(lambda:f.read(1024*1024),b""):
            digest.update(j)
    provenance=json.loads((source/"provenance.json").read_text())
    assert digest.hexdigest()==provenance["weight_sha256"]
    conf=json.loads((source/"config.yaml").read_text())
    ids=json.loads((source/"vocab.json").read_text())["stoi"]
    m=MatterGPT(MatterGPTConfig(**conf["params"]))
    m.load_state_dict(torch.load(b,map_location="cpu",weights_only=True),strict=True)
    return m.eval().to(DEVICE),Grammar(ids),read_jsonl(source/"samples.jsonl"),provenance


def inputs(recs,g):
    x=torch.full((len(recs),1),g.stoi[">"],device=DEVICE,dtype=torch.long)
    p=torch.tensor([list(r["condition"].values()) for r in recs],device=DEVICE,dtype=torch.float32)
    sym=torch.eye(7,device=DEVICE)[[SYSTEMS.index(r["target_system"]) for r in recs]]
    return x,p,sym


@torch.inference_mode()
def decode(m,g,recs,rng,spec,native=False):
    set_seed(rng)
    x,p,sym=inputs(recs,g)
    steps=m.get_block_size()
    if native:
        v=m.sample(x,steps,temperature=spec["t"],top_k=spec["k"],top_p=spec["p"],
                   do_sample=not spec.get("greedy",False),prop=p,sym=sym).tolist()
        return v,[{} for _ in recs]
    arm=spec.get("constraint",0)
    state=[State(g) for _ in recs] if arm else []
    receipts=[dict(changed_top_choice=0,eos_rejected_steps=[],dead_step=None,masked_steps=0) for _ in recs]
    for step in range(steps):
        logits=m(x,prop=p,sym=sym)[0][:,-1,:]/spec["t"]
        if arm:
            mask=torch.zeros(logits.shape,dtype=torch.bool,device="cpu")
            for i,s in enumerate(state):
                r=receipts[i]
                if r["dead_step"] is not None:
                    allowed={"<"}
                else:
                    allowed=s.allowed(steps-step,arm)
                    if allowed==set():
                        r["dead_step"]=step
                        allowed={"<"}
                if allowed is None:
                    continue
                mask[i,:]=True
                mask[i,[g.stoi[w] for w in allowed]]=False
                if s.phase!="ended" and r["dead_step"] is None:
                    r["masked_steps"]+=1
                    if "<" not in allowed:
                        r["eos_rejected_steps"].append(step)
            gm=mask.to(DEVICE)
            best=logits.argmax(dim=1)
            blocked=gm.gather(1,best[:,None]).flatten().tolist()
            for i,b in enumerate(blocked):
                if b and state[i].phase!="ended" and receipts[i]["dead_step"] is None:
                    receipts[i]["changed_top_choice"]+=1
            logits=logits.masked_fill(gm,float("-inf"))
        probs=softmax(filtered(logits,spec["k"],spec["p"]),dim=-1)
        out=torch.topk(probs,k=1,dim=-1)[1] if spec.get("greedy",False) else torch.multinomial(probs,1)
        if arm:
            for s,i in zip(state,out.flatten().tolist()):
                s.append(g.itos[i])
        x=torch.cat((x,out),dim=1)
    answer=x[:,1:].tolist()
    if arm:
        for i,s in enumerate(state):
            receipts[i].update(final_phase=s.phase,n_nodes=s.n,covered=len(s.covered),duplicates=s.duplicates,
                               first_unaddressable_node=s.n>len(g.indices))
    return answer,receipts


def readout(row,words,ids,tag,receipt,rng):
    ws=[words[i] for i in ids]
    end=ws.index("<") if "<" in ws else None
    content=[w for w in ws if w!="<"]
    return dict(candidate_id=row["candidate_id"],condition=row["condition"],target_system=row["target_system"],
                rng_seed=rng,token_ids=ids,first_eos=end,slices=" ".join(content),slices_first_eos=" ".join(ws[:end]),
                valid_envelope=end is not None and ">" not in ws and all(w=="<" for w in ws[end+1:]),
                content_tokens=len(content),arm=tag,ar_steps=len(ids),**receipt)


@torch.inference_mode()
def teacher(m,g,recs):
    for start in range(0,len(recs),16):
        chunk=recs[start:start+16]
        bos,props,sym=inputs(chunk,g)
        h=min(415,max(next((i+1 for i,t in enumerate(r["token_ids"]) if t==g.stoi["<"]),415) for r in chunk))
        y=torch.tensor([r["token_ids"][:h] for r in chunk],dtype=torch.long,device=DEVICE)
        x=torch.cat((bos,y[:,:-1]),1)
        z=m(x,prop=props,sym=sym)[0].float()
        lp=log_softmax(z,dim=-1).gather(2,y[:,:,None]).squeeze(2).tolist()
        top=z.argmax(dim=-1).tolist()
        for i,r in enumerate(chunk):
            j=next((t for t,w in enumerate(r["token_ids"]) if w==g.stoi["<"]),None)
            end=j if j is not None else h
            eos=None
            if j is not None:
                a=z[i,j]; eid=g.stoi["<"]
                selected=softmax(filtered((a/0.9).unsqueeze(0),50,.9),dim=-1)
                eos=dict(rank=int((a>a[eid]).sum().item())+1,base_probability=float(softmax(a,dim=-1)[eid]),
                         sampled_probability=float(selected[0,eid]),argmax=g.itos[top[i][j]])
            yield dict(candidate_id=r["candidate_id"],eos=eos,mean_nll=-sum(lp[i][:end])/max(1,end),
                       token_correct=[t==w for t,w in zip(top[i][:(end+1)],r["token_ids"][:(end+1)])])


def heldout(which,g):
    labels={"eform":["formation_energy_per_atom"],"bandgap":["band_gap"],"joint":["formation_energy_per_atom","band_gap"]}[which]
    for i,r in enumerate(csv.DictReader((P14/"data/splits/test.csv").open())):
        words=r["SLICES"].strip().split()
        row=[g.stoi[w] for w in words]+[g.stoi["<"]]*(415-len(words))
        yield dict(candidate_id=i,condition={k:float(r[k]) for k in labels},target_system=r["crystal_system"],token_ids=row)


def write_many(path,items):
    with path.open("x",buffering=1) as f:
        for item in items:
            f.write(json.dumps(item,allow_nan=False)+"\n")


def one(run,gpu,pilot,replay_only=False):
    m,g,old,pr=load_run(run)
    target=P15/"runs"/run
    target.mkdir(exist_ok=False)
    start=time.monotonic()
    block=next((b for b in CFG["blocks"] if b["run"]==run),None)
    if block:
        spec=CFG["arms"]["E0"]
        replay=[]
        rt=time.monotonic()
        for offset in range(0,CFG["replay"][run],20):
            orig=old[offset:offset+20]
            seed=orig[0]["rng_seed"]
            assert {r["rng_seed"] for r in orig}=={seed}
            ids,_=decode(m,g,orig,seed,spec,native=True)
            if offset==0:
                extended,_=decode(m,g,orig,seed,spec)
                assert extended==ids,"Custom filtering / RNG is not native-equivalent"
            for row,new in zip(orig,ids):
                replay.append(dict(candidate_id=row["candidate_id"],identity=new==row["token_ids"],
                                   raw_dtype="int64",actual_ids=new))
        write_many(target/"replay.jsonl",replay)
        if not all(r["identity"] for r in replay):
            raise RuntimeError(f"Replay mismatch in {run}")
        print(run,"replay",len(replay),time.monotonic()-rt,flush=True)
    timings={}
    if block and pilot:
        for arm,spec in CFG["arms"].items():
            tm=time.monotonic()
            ids,receipts=decode(m,g,old[:20],block["rng"],spec)
            write_many(target/f"{arm}.jsonl",(readout(row,g.itos,v,arm,q,block["rng"])
                        for row,v,q in zip(old[:20],ids,receipts)))
            timings[arm]=time.monotonic()-tm
            print(run,arm,timings[arm],flush=True)
    else:
        assert not replay_only
    write_many(target/"historical_probabilities.jsonl",teacher(m,g,old))
    hold=list(heldout(run.split("_")[1],g))
    agg=defaultdict(lambda:[0,0])
    for row,pred in zip(hold,teacher(m,g,hold)):
        for t,ans in zip(row["token_ids"],pred["token_correct"]):
            agg[g.itos[t]][0]+=int(ans)
            agg[g.itos[t]][1]+=1
    (target/"heldout_token_accuracy.json").write_text(json.dumps(agg,indent=2))
    (target/"timing.json").write_text(json.dumps(dict(timing_s=timings,whole_wall_s=time.monotonic()-start,
                 gpu=gpu,weight=pr["weight_sha256"],torch=torch.__version__),indent=2))


def main():
    a=argparse.ArgumentParser()
    a.add_argument("--gpu",type=int,choices=[3,4],required=True)
    opts=a.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==str(opts.gpu)
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)=="NVIDIA H20"
    assert str(torch.cuda.get_device_properties(0).uuid)=={3:"2039727b-863c-3e9b-1afd-e86dcf85faa3",4:"c88dde9b-2dd9-d071-2dd7-adb5376e6946"}[opts.gpu]
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    for b in CFG["blocks"]:
        if b["gpu"]==opts.gpu:
            one(b["run"],opts.gpu,True)
    chosen={b["run"] for b in CFG["blocks"]}
    for p in sorted((P14/"experiments").glob("baseline_*")):
        if p.name not in chosen and json.loads((p/"provenance.json").read_text())["gpu_physical_index"]==opts.gpu:
            one(p.name,opts.gpu,False)


if __name__=="__main__":
    main()
