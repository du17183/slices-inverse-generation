"""One-seed matched MLE, RFT and MLE-anchored fixed-pool MRT pilot."""
import argparse
import sys
import time
from pathlib import Path

_PROJECT=Path(__file__).resolve().parents[3]
for rel in ("repositories/SLICES-v4.0.2/src","experiments/P16_constraint_validation/src"):
    sys.path.insert(0,str(_PROJECT/rel))
import slices.core

import torch
from torch.nn.utils import clip_grad_norm_
from constraints import Grammar
from gpu30 import GPU
from io32 import DATA,D,EOS,HERE,M,P27,SYSTEMS,STOI,csv_out,digest,dump,read,rows,seed
from kv import KVDecoder
from loss31 import pack
from model24 import load_m1,optimizer
from mrt_schedule32 import training_row
from pipeline30 import Pipeline,choose_cpus
from risk32 import expected_risk
from sample30 import decode,package


def model_values(model,records,with_bf16=False):
    x,y,p,system,mask=pack(records,"cuda")
    with torch.autocast("cuda",enabled=with_bf16,dtype=torch.bfloat16):
        logits=model(x,prop=p,sym=system)[0]
    actual=logits.float().log_softmax(dim=-1).gather(-1,y.unsqueeze(-1)).squeeze(-1)
    return (actual*mask).sum(-1),mask.sum(-1),actual.gather(1,(mask.sum(-1,keepdim=True)-1)).flatten()


def db_rows(part):
    return {r["Group_ID"]:dict(target_ids=[*[STOI[w] for w in r["SLICES"].split()],EOS],
                target=float(r["Energy"]),system=r["Crystal_System"])
            for r in rows(P27/f"data_manifest/A_{part}.csv")}


@torch.inference_mode()
def validation(model,original,mixed):
    model.eval()
    nll=eos=0.
    n=0
    t=[]
    for j in range(0,len(original),16):
        bank=original[j:j+16]
        scores,tokens,e=model_values(model,bank)
        nll-=float(scores.sum())
        eos-=float(e.sum())
        n+=int(tokens.sum())
    for bank in mixed:
        scores,_,_=model_values(model,bank)
        labels=torch.tensor([r["risk"] for r in bank],dtype=torch.float32,device=scores.device)
        risk,q=expected_risk(scores,labels,M["alpha"])
        t.append(float(risk))
    return dict(nll=nll/n,eos_nll=eos/len(original),candidate_risk=sum(t)/len(t),val_tokens=n,val_rows=len(original))


def train(model,arm,budget,db,valid,mixed_val,where,gpu,seed_train,pool_shapes):
    torch.manual_seed(seed_train)
    torch.cuda.manual_seed_all(seed_train)
    opt=optimizer(model)
    for g in opt.param_groups:
        g["lr"]=M["lr"]
    begin=time.monotonic()
    val=validation(model,valid,mixed_val)
    initial=val["nll"]
    check=[dict(step=0,**val)]
    consecutive=0
    concentrated=0
    output=[]
    for step,keys in enumerate(budget,1):
        gpu.validate()
        model.train()
        bank=[db[k] for k in keys]
        opt.zero_grad(set_to_none=True)
        score,n,eos=model_values(model,bank,with_bf16=True)
        nll=-score.sum()/n.sum()
        risk=q=active=ess=None
        if arm=="M3":
            labels=torch.tensor([r["risk"] for r in bank],dtype=torch.float32,device=score.device)
            pos=(labels==0)
            assert pos.any() and (~pos).any()
            active=-score[pos].sum()/n[pos].sum()
            groups=pool_shapes[step-1]
            assert sum(groups)==len(bank)
            estimates=[expected_risk(v,y,M["alpha"]) for v,y in zip(score.split(groups),labels.split(groups),strict=True)]
            risk=torch.stack([item[0] for item in estimates]).mean()
            q=torch.cat([item[1] for item in estimates])
            ess=[float(p.detach().square().sum().reciprocal()) for _,p in estimates]
            concentrated=concentrated+1 if max(ess)<1.10 else 0
            if concentrated>=10:
                raise RuntimeError("Candidate mass collapsed in both pools for ten updates")
            loss=active+M["risk_weight"]*risk
        else:
            loss=nll
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite sequence objective")
        loss.backward()
        grad=float(clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True))
        if grad>1000.:
            raise FloatingPointError(f"Gradient explosion: {grad}")
        opt.step()
        output.append(dict(step=step,mean_nll=float(nll.detach()),loss=float(loss.detach()),grad_norm=grad,
            eos_nll=float(-eos.detach().mean()),num_targets=int(n.sum()),rows=len(bank),sequence_mean=float(n.float().mean()),
            risk=None if risk is None else float(risk.detach()),
            winner_anchor_nll=None if active is None else float(active.detach()),
            q_values=None if q is None else q.detach().tolist(),effective_sizes=ess,
            label_vector=None if q is None else labels.tolist(),request_ids=keys,elapsed_s=time.monotonic()-begin))
        if step%40==0 or step==len(budget):
            val=validation(model,valid,mixed_val)
            check.append(dict(step=step,**val))
            print(f"{arm} update {step}: holdout NLL {val['nll']:.5f} risk {val['candidate_risk']:.5f}",flush=True)
            dump(where/f"updates_through_{step:04d}.json",output)
            dump(where/f"validation_through_{step:04d}.json",check)
            consecutive=consecutive+1 if val["nll"]-initial>M["max_holdout_nll_increase"] else 0
            if consecutive>=M["nll_stop_consecutive"]:
                raise RuntimeError(f"{arm} held-out NLL gate STOP")
    torch.cuda.synchronize()
    update_and_guard_s=time.monotonic()-begin
    weight=where/"model.pt"
    temp=weight.with_suffix(".partial")
    torch.save(model.state_dict(),temp)
    temp.replace(weight)
    dump(where/"train_receipt.json",dict(weight_sha=digest(weight),updates=len(output),num_targets=sum(r["num_targets"] for r in output),
          rows=sum(r["rows"] for r in output),train_and_guard_s=update_and_guard_s,steps=check,training_seed=seed_train))
    return weight


def generate(model,arm,identity,gpu,where,pool):
    grammar=Grammar(STOI)
    timings=[]
    for method in ("C0","C2"):
        for block_id in range(5):
            gpu.validate()
            request=[dict(candidate_id=i,condition={"formation_energy_per_atom":-1.0},target_system=SYSTEMS[i%7])
                     for i in range(block_id*20,(block_id+1)*20)]
            block=dict(id=f"paired:{block_id:02d}",task="eform",train_seed=D["seed_train"],requests=request,
                rng=seed("heldout_eval",block_id)%2**32)
            raw,log,timing=decode(KVDecoder(model),grammar,request,block["rng"],method)
            labels=list(package(block,method,raw,log,grammar,identity,f"mrt:{arm}:{block['id']}"))
            dest=where/f"{method}_{block_id:02d}"
            dest.mkdir()
            dump(dest/"raw.json",labels)
            timings.append(dict(decoder=method,block=block["id"],**timing))
            for label in labels:
                pool.send(dest/"evaluation",label)
    results=pool.drain()
    assert len(results)==200 and len({r["sample_id"] for r in results})==200
    dump(where/"outcomes.json",results)
    csv_out(where/"generation_batches.csv",timings)


def run(uuid):
    setup=read(DATA/"mrt_schedule.json")
    assert read(DATA/"mrt_risk_gate.json")["passed"]
    assert setup["risk_labels_sha"]==digest(DATA/"risk_labels.json")
    assert setup["mixed_pools_sha"]==digest(DATA/"mixed_pools.json")
    gpu=GPU(uuid,HERE/"logs/pilot_gpu_telemetry.csv")
    base=HERE/"runs/pilot"
    base.mkdir(exist_ok=False)
    p=None
    try:
        prepared=read(DATA/"mixed_pools.json")
        bank={r["sample_id"]:training_row(r) for lot in prepared if lot["meta"]["split"]=="train" for r in lot["items"]}
        mixed_val=[[training_row(r) for r in lot["items"]] for lot in prepared if lot["meta"]["split"]=="validation"]
        v=list(db_rows("val").values())
        seed0=D["seed_train"]
        for a in ("M0","M1","M2","M3"):
            folder=base/a
            folder.mkdir()
            model,init_weight=load_m1("eform",seed0)
            assert init_weight==read(DATA/"mrt_cpu_gate.json")["initial_weights"][str(seed0)]
            if a=="M0":
                dump(folder/"initialization.json",init_weight)
            else:
                model.cuda()
                weight=train(model,a,setup["schedules"][a],db_rows("train") if a=="M1" else bank,v,mixed_val,folder,gpu,seed0,setup["candidate_rows_per_pool"])
                assert read(folder/"train_receipt.json")["num_targets"]==setup["budgets"][a]["train_tokens"]
            del model
            torch.cuda.empty_cache()
        p=Pipeline(HERE/"runtime/pilot",M["cpu_workers"],96,choose_cpus(0,M["cpu_workers"]))
        for a in ("M0","M1","M2","M3"):
            folder=base/a
            model,initial=load_m1("eform",seed0)
            identity=initial["sha256"]
            if a!="M0":
                weight=folder/"model.pt"
                identity=digest(weight)
                assert identity==read(folder/"train_receipt.json")["weight_sha"]
                model.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True),strict=True)
            model.eval().cuda()
            generate(model,a,identity,gpu,folder,p)
            print(a,"complete",flush=True)
            del model
            torch.cuda.empty_cache()
        gpu.validate()
        dump(base/"receipt.json",dict(authorized_gpu=uuid,exclusive_card_seconds=gpu.elapsed(),workers=M["cpu_workers"],worker_warm_s=p.warm_seconds))
    finally:
        if p is not None:
            p.close()
        gpu.finish()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("uuid")
    run(p.parse_args().uuid)
