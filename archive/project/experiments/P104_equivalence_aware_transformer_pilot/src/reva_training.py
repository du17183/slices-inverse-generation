"""Train both arms through frozen MatterGPT MLE and checkpoint each committed step range."""
import argparse
from collections import Counter
import os
import random
import socket
import time

from common104 import *
from equivalence_sampler import BATCH, SEEDS, view_for

def gate(card):
    if not (M/"P104_preflight.sha256").is_file():
        raise RuntimeError("missing sealed CPU gate")
    for line in (M/"P104_preflight.sha256").read_text().splitlines():
        h,f=line.split("  ",1)
        assert sha(H/f)==h, f
    a=load(M/"GPU_preflight.json")
    assert socket.gethostname().split(".")[0] == "compute-2"
    assert card in (0,6)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == a["cards"][str(card)]["uuid"]

def training_panel(tape, seed, stage):
    c=load(M/"training_contract.json")
    sh=c["schedules"][str(seed)]["tape_sha256"]
    fn=D/f"training_order_{seed}.npy"
    assert sha(fn)==sh
    import numpy as np
    a=np.load(fn)
    assert len(a)==625
    return a

def init(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

def atomic_pt(path, payload):
    import torch
    tmp=path.with_suffix(".partial")
    torch.save(payload,tmp)
    tmp.replace(path)

def valid_rows(split):
    from equivalent_view_validator import text
    return load(asset(62, f"equivalent_views/{split}.json"))

def panel(model, originals, views=("A0",)):
    from torch.nn import functional as F
    import torch
    from data45 import SYSTEMS, EOS
    data=[]
    old=model.training
    model.eval()
    with torch.inference_mode():
        for lo in range(0,len(originals),BATCH):
            a=originals[lo:lo+BATCH]
            p=torch.tensor([[r["energy"]] for r in a],device="cuda")
            s=torch.eye(7,device="cuda")[[SYSTEMS.index(r["system"]) for r in a]]
            for tag in views:
                seq=[r[tag] for r in a]
                lens=[len(r)-1 for r in seq]
                n=max(lens)
                x=torch.tensor([r[:-1]+[EOS]*(n-l) for r,l in zip(seq,lens)],device="cuda")
                y=torch.tensor([r[1:]+[-100]*(n-l) for r,l in zip(seq,lens)],device="cuda")
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    z=model.base(x,prop=p,sym=s)[0]
                loss=F.cross_entropy(z.float().transpose(1,2),y,ignore_index=-100,reduction="none").sum(1).tolist()
                for r,l,v in zip(a,lens,loss,strict=True):
                    data.append(dict(structure_id=r["group"],view=tag,tokens=l,full_nll=v,token_nll=v/l))
    model.train(old)
    return data

def train(card, seed, arm, initial_smoke=False):
    gate(card)
    import numpy as np
    import torch
    import train79
    from arch46 import Replica
    torch.set_num_threads(1)
    assert torch.cuda.device_count()==1 and "H20" in torch.cuda.get_device_name(0),torch.cuda.get_device_name(0)
    assert seed in SEEDS and arm in ("MLE","REVA")
    contract=load(M/"training_contract.json")
    auth=load(M/"GPU_preflight.json")
    cpu_gate=load(D/"leakage.json")
    base=Path(contract["source"]["path"])
    assert sha(base)==contract["source"]["sha"]==cpu_gate["lineage"]["initial"]["sha"]
    source=asset(81,"manifests/D20000_rows.json")
    assert sha(source)==contract["dataset_asset_sha256"]
    rows20=load(source)
    val=valid_rows("val") if not initial_smoke else []
    optset=load(D/"P104_training_views_token_ids.json")
    tape=training_panel(contract["schedules"],seed,"train")
    root=H/"checkpoints"/str(seed)/arm
    if initial_smoke:
        root=H/"data"/"smoke"/arm
    root.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    init(seed)
    model=Replica("M1",42).cuda().train()
    opt=train79.opt_for(model)
    init(seed)
    torch.cuda.reset_peak_memory_stats()
    log=root/"updates.jsonl"
    resume=root/"resume.pt"
    first=0
    history_count=Counter()
    if initial_smoke:
        maximum=12
        saves=()
    else:
        plan=load(M/"P104_phase_resource_plan.json")
        maximum=plan["updates_per_arm"]
        assert maximum==625, "protocol requires equal complete-epoch exposure"
        saves=(0,250,500,maximum)
    if resume.exists():
        old=torch.load(resume,map_location="cpu",weights_only=True)
        assert (old["seed"],old["arm"],old["source_sha256"])==(seed,arm,contract["source"]["sha"])
        first=old["step"]
        if first==maximum and (root/"done.json").exists():
            return
        model.load_state_dict(old["model"],strict=True)
        opt.load_state_dict(old["optimizer"])
        torch.set_rng_state(old["cpu_rng"])
        torch.cuda.set_rng_state(old["cuda_rng"])
        history_count.update(old["totals"])
        lines=log.read_text().splitlines()
        if len(lines)>first:
            (root/f"interrupted_after_{first}_{time.time_ns()}.log").write_text("\n".join(lines[first:])+"\n")
            log.write_text("\n".join(lines[:first])+"\n")
        assert len(lines)>=first
    elif log.exists():
        (root/f"interrupted_before_commit_{time.time_ns()}.log").write_bytes(log.read_bytes())
        log.unlink()

    def snapshot(step):
        state=dict(step=step,arm=arm,seed=seed,model=model.state_dict(),source_sha256=contract["source"]["sha"])
        val_rows=panel(model,val)
        sel=sum(q["full_nll"] for q in val_rows)/sum(q["tokens"] for q in val_rows)
        atomic_pt(root/f"step_{step}.pt",state)
        save(root/f"step_{step}.json",dict(step=step,dev_nll=sel,totals=dict(history_count)))
        if step:
            atomic_pt(resume,state|dict(optimizer=opt.state_dict(),cpu_rng=torch.get_rng_state(),
                                        cuda_rng=torch.cuda.get_rng_state(),totals=dict(history_count)))
    if not first and 0 in saves and not (root/"step_0.json").exists():
        snapshot(0)
    for step in range(first+1,maximum+1):
        samples=[]
        changed=0
        lookup=tape[step-1]
        for j,index in enumerate(lookup):
            r=rows20[int(index)]
            raw=view_for(r,optset,arm,seed,(step-1)*BATCH+j)
            assert len(raw)==len(r["ids"])
            changed+=list(raw)!=r["ids"]
            samples.append(r|dict(ids=list(raw)))
        rec=train79.update(model,opt,samples)
        assert rec["tokens"]==sum(len(row["ids"])-1 for row in samples) and rec["auxiliary_tokens"]==0
        history_count.update(tokens=rec["tokens"],exposures=len(samples),views=changed,
                             event_s=rec["gpu_event_s"],update_wall_s=rec["step_wall_s"])
        with log.open("a") as f:
            f.write(canonical(rec|dict(step=step,views=changed))+"\n")
        if step in saves:
            snapshot(step)
        if step%100==0:
            print(seed,arm,step,dict(history_count),flush=True)
    selected=None
    if not initial_smoke:
        assert history_count["exposures"]==20000 and history_count["tokens"]==contract["schedules"][str(seed)]["main_tokens"]
        expected_views=contract["schedules"][str(seed)]["reva_alternative_exposures"] if arm=="REVA" else 0
        assert history_count["views"]==expected_views
        selected=min((load(root/f"step_{step}.json") for step in saves),key=lambda x:(x["dev_nll"],x["step"]))
        selected["path"]=str(root/f"step_{selected['step']}.pt")
        selected["sha256"]=sha(Path(selected["path"]))
    save(root/"done.json",dict(seed=seed,arm=arm,updates=maximum,card=card,card_uuid=auth["cards"][str(card)]["uuid"],
         torch=torch.__version__,totals=dict(history_count),selected=selected,wall_s=time.monotonic()-start,
         peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved()))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("card",type=int)
    p.add_argument("seed",type=int)
    p.add_argument("arm")
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    train(a.card,a.seed,a.arm,a.smoke)
