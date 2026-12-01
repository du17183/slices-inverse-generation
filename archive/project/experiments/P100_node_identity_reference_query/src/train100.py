"""Fit/evaluate small reference heads on archived FP32 representations."""
import argparse
import gc
import os
import socket
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from metrics100 import *
from reference100 import ReferenceHead,BASE_VARIANTS,CONTROLS,FACTORS,cpu_invariance

DEVICE=torch.device("cuda:0")
KEYFIELDS=("query_h","node_h","node_elem","node_pos","group_index","gold","role","anchor","legal")


def stage_tensor(a):
    return {k:torch.from_numpy(a[k]).to(DEVICE) for k in KEYFIELDS}


def feed(model, a, selected):
    groups=a["group_index"][selected].long()
    return model(a["query_h"][selected],a["node_h"][groups],a["node_elem"][groups].long(),
                 a["node_pos"][groups].long(),a["role"][selected].long(),a["anchor"][selected].long(),a["legal"][selected])


def base_params(seed):
    case=next(c for c in read(M/"cases.json") if (c["seed"],c["arm"])==(seed,"PRA"))
    p=Path(case["path"])
    assert sha(p)==case["sha256"]
    w=torch.load(p,weights_only=True,map_location="cpu")
    assert (w["seed"],w["arm"],w["step"])==(seed,"PRA",2000)
    base=w["model"]
    def find(x):
        out=[v for k,v in base.items() if k.endswith("structure."+x+".weight")]
        assert len(out)==1 and out[0].shape==(96,512)
        return out[0].clone()
    return case,find("key"),find("query")


def dev_scores(holdout,logp):
    v=cond_log(holdout,"vocab")
    out=dict(pointer=score(holdout,logp),fused=score(holdout,native_gate_readout(holdout,logp)))
    sens=[dict(alpha=a,**score(holdout,blend(v,logp,a))) for a in CFG["alpha_grid"]]
    least=min(x["nll"] for x in sens)
    chosen=min(x["alpha"] for x in sens if x["nll"]<=least+1e-8)
    return out,sens,chosen


@torch.no_grad()
def predict(model, a, number):
    result=[]
    for start in range(0,number,512):
        s=slice(start,min(number,start+512))
        result.append(feed(model,a,s).float().log_softmax(dim=1).cpu().numpy().astype(float))
    return np.concatenate(result)


def run_train(seed,variants):
    case,k,q=base_params(seed)
    train=archive(seed,"PRA","train")
    dev=archive(seed,"PRA","dev")
    assert set(train["group_ids"]).isdisjoint(dev["group_ids"])
    a,b=stage_tensor(train),stage_tensor(dev)
    rng=np.random.default_rng(seed+100)
    steps=CFG["updates"]
    assert steps<=1000
    order=rng.integers(0,len(a["gold"]),size=(steps,CFG["batch_size"]),dtype=np.int64)
    indices=torch.from_numpy(order).to(DEVICE)
    model_checks=[]
    for variant in variants:
        path=D/f"head_{seed}_{variant}.pt"
        doc=path.with_suffix(".json")
        if doc.exists():
            assert read(doc)["checkpoint_sha256"]==sha(path)
            model_checks.append(read(doc))
            continue
        assert not path.exists()
        model=ReferenceHead(variant,k,q).to(DEVICE)
        if variant==variants[0]:
            first=predict(model,b,128)
            native=p_log(dev)[:128]
            finite=np.isfinite(native)
            assert np.allclose(first[finite],native[finite],atol=2e-5,rtol=2e-6)
        torch.cuda.reset_peak_memory_stats()
        opt=torch.optim.AdamW(model.parameters(),lr=CFG["lr"],weight_decay=.01)
        ep=time.monotonic()
        trace=[]
        model.train()
        for i,ind in enumerate(indices):
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(feed(model,a,ind),a["gold"][ind].long())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if i in (0,steps-1) or (i+1)%32==0:
                trace.append(dict(update=i+1,loss=float(loss.detach().cpu())))
        torch.cuda.synchronize()
        wall=time.monotonic()-ep
        model.eval()
        start_pred=time.monotonic()
        logp=predict(model,b,len(dev["gold"]))
        torch.cuda.synchronize()
        dev_s=time.monotonic()-start_pred
        evaluation,sens,alpha=dev_scores(dev,logp)
        tmp=path.with_suffix(".partial.pt")
        torch.save(dict(seed=seed,variant=variant,steps=steps,base_sha256=case["sha256"],state=model.state_dict()),tmp)
        tmp.replace(path)
        count=sum(p.numel() for p in model.parameters())
        rec=dict(seed=seed,variant=variant,checkpoint=str(path.relative_to(HOME)),
                 checkpoint_sha256=sha(path),base_checkpoint_sha256=case["sha256"],parameters=count,additional=count-2*512*96,
                 updated=count,steps=steps,draws=steps*CFG["batch_size"],train_endpoints=len(a["gold"]),
                 train_order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),wall_seconds=wall,dev_inference_seconds=dev_s,
                 peak_bytes=torch.cuda.max_memory_allocated(),gpu_physical=int(os.environ["P100_PHYS"]),
                 metrics=evaluation,dev_alpha_sensitivity=sens,selected_alpha=alpha,loss_trace=trace)
        dump(doc,rec)
        model_checks.append(rec)
        print("TRAIN",seed,variant,round(wall,2),evaluation["pointer"]["top1"],evaluation["pointer"]["nll"],flush=True)
    del a,b
    torch.cuda.empty_cache()
    return model_checks


def run_test(seed):
    c,k,q=base_params(seed)
    lock=read(M/"heldout_lock.json")
    assert lock["analysis_config_sha"]==sha(M/"analysis_config.json")
    pack=archive(seed,"PRA","test")
    tensors=stage_tensor(pack)
    tested=[]
    for variant in lock["variants"]:
        item=lock["models"][f"{seed}_{variant}"]
        pt=HOME/item["checkpoint"]
        assert sha(pt)==item["checkpoint_sha256"]
        save=D/f"test_{seed}_{variant}.npz"
        side=save.with_suffix(".json")
        if side.exists():
            assert sha(save)==read(side)["sha256"]
            tested.append(read(side))
            continue
        model=ReferenceHead(variant,k,q)
        record=torch.load(pt,map_location="cpu",weights_only=True)
        assert (record["seed"],record["variant"],record["base_sha256"])==(seed,variant,c["sha256"])
        model.load_state_dict(record["state"],strict=True)
        model.eval().requires_grad_(False).to(DEVICE)
        started=time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        logp=predict(model,tensors,len(pack["gold"])).astype("float32")
        torch.cuda.synchronize()
        wall=time.monotonic()-started
        tmp=save.with_suffix(".partial.npz")
        np.savez(tmp,logp=logp)
        tmp.replace(save)
        out=dict(seed=seed,variant=variant,sha256=sha(save),checkpoint_sha256=sha(pt),
                 file=str(save.relative_to(HOME)),wall_s=wall,peak_bytes=torch.cuda.max_memory_allocated(),
                 n=len(logp),gpu_physical=int(os.environ["P100_PHYS"]))
        dump(side,out)
        tested.append(out)
        print("TEST",seed,variant,len(logp),round(wall,3),flush=True)
    del tensors
    return tested


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--card",type=int,required=True)
    s=cli.parse_args()
    stage=os.environ["P100_STAGE"]
    assert socket.gethostname()=="compute-2" and read(M/"mechanism_gate.json")["status"]=="PASS"
    assert int(os.environ["P100_PHYS"])==s.card and torch.cuda.device_count()==1
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    result=[]
    if stage=="train":
        dump(M/f"cpu_causality_card{s.card}.json",cpu_invariance())
    for i,seed in enumerate(SEEDS):
        if (0,6)[i%2]!=s.card:
            continue
        if stage=="train":
            result.extend(run_train(seed,BASE_VARIANTS))
        elif stage=="combine":
            assert read(M/"combined_gate.json")["admitted"]
            result.extend(run_train(seed,("ICRA","ICRA_Control")))
        elif stage=="test":
            result.extend(run_test(seed))
        else:
            raise ValueError(stage)
    dump(M/f"{stage}_card{s.card}.json",result)


if __name__=="__main__":
    main()
