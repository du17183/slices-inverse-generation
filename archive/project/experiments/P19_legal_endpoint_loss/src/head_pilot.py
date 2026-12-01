"""Train only cloned output heads, with paired minibatches and sealed tuning."""
from pathlib import Path
import os
import time

import numpy as np
import torch
from torch.nn import functional as F

from objectives import candidate_mask,joint_losses
from p19_common import HERE,M1,PLAN,codebook,dump,read,sha

ARMS=[dict(label="M1_init",full=0.,legal=0.,family="M1_init",weight=0.),
      dict(label="L0",full=0.,legal=0.,family="L0",weight=0.)]+[
          dict(label=f"{f}_{w:g}",full=w if f=="L1" else 0.,legal=w if f=="L2" else 0.,
               family=f,weight=w) for f in ("L1","L2") for w in PLAN["weights"]]
VOCAB=codebook()
IDS=torch.tensor([VOCAB[str(i)] for i in range(20)],dtype=torch.long)
TOKEN_IDS=IDS.numpy()


def partition(name,keys):
    files=sorted((HERE/"data/cache").glob(f"{name}_*.npz"))
    wanted=read(HERE/"configs/panels.json")[name]
    assert len(files)==PLAN["cache_shards_per_partition"]
    buffers={k:[] for k in ("groups",*keys)}
    for file in files:
        with np.load(file,allow_pickle=False) as x:
            for k in buffers:
                buffers[k].append(np.asarray(x[k]))
    arrays={k:np.concatenate(v) for k,v in buffers.items()}
    order={key:i for i,key in enumerate(arrays["groups"])}
    assert len(order)==len(wanted) and set(order)==set(wanted)
    cursor=[order[key] for key in wanted]
    out={"groups":np.array(wanted)}
    for k in keys:
        v=arrays[k][cursor]
        out[k]=torch.from_numpy(v.astype(np.int64)) if k=="mask_bits" else torch.from_numpy(v)
    return out


def shuffled_order(n,panel):
    g=torch.Generator().manual_seed(PLAN["train_seed_base"]+panel)
    needed=PLAN["steps"]*PLAN["batch"]
    sequence=[]
    while sum(len(x) for x in sequence)<needed:
        sequence.append(torch.randperm(n,generator=g))
    return torch.cat(sequence)[:needed].reshape(PLAN["steps"],PLAN["batch"])


def train(panel,initial):
    sample=partition(f"train{panel}",("hidden","gold","mask_bits","roles"))
    idx=shuffled_order(len(sample["groups"]),panel)
    dump(f"data/panel{panel}_training_order.json",dict(groups=sample["groups"].tolist(),batches=idx.tolist()))
    weight=torch.nn.Parameter(initial[None].repeat(len(ARMS)-1,1,1))
    optimizer=torch.optim.AdamW([weight],lr=PLAN["lr"],betas=tuple(PLAN["betas"]),weight_decay=PLAN["decay"])
    w=torch.tensor([a["full"] for a in ARMS[1:]])
    a=torch.tensor([a["legal"] for a in ARMS[1:]])
    started=time.monotonic()
    loss_history=[]
    end_n=[]
    for step,rows in enumerate(idx):
        optimizer.zero_grad(set_to_none=True)
        h=sample["hidden"][rows].reshape(-1,initial.shape[-1])
        y,r,b=(sample[k][rows].flatten() for k in ("gold","roles","mask_bits"))
        logits=torch.matmul(h,weight.transpose(1,2))
        total,ar,weighted,legal=joint_losses(logits,y,r,b,IDS,w,a)
        if not torch.isfinite(total).all():
            raise FloatingPointError(f"Nonfinite loss panel{panel} step{step}")
        total.sum().backward()
        if not torch.isfinite(weight.grad).all():
            raise FloatingPointError(f"Nonfinite gradient panel{panel} step{step}")
        grad=weight.grad.flatten(1).norm(dim=1)
        optimizer.step()
        end_n.append(int(r.gt(0).sum()))
        loss_history.append(dict(step=step+1,total=total.tolist(),ar=ar.tolist(),endpoint_vocab=weighted.tolist(),
                                 endpoint_legal=legal.tolist(),gradient_norm=grad.tolist()))
        if (step+1)%40==0:
            print(f"panel {panel} step {step+1} elapsed {time.monotonic()-started:.1f}s",flush=True)
    assert not torch.cuda.is_initialized()
    frozen=weight.detach().clone()
    with (HERE/f"data/panel{panel}_trained_heads.npy").open("xb") as f:
        np.save(f,frozen.numpy(),allow_pickle=False)
    dump(f"data/panel{panel}_training.json",dict(arms=ARMS[1:],steps=len(idx),batch=PLAN["batch"],
        endpoint_count=end_n,elapsed_s=time.monotonic()-started,
        amplitude=(frozen-initial[None]).abs().flatten(1).max(-1).values.tolist(),full_log=loss_history))
    return torch.cat((initial[None],frozen))


@torch.inference_mode()
def evaluate(panel,name,weights):
    data=partition(name,("hidden","logits","gold","mask_bits","roles"))
    out={}
    for i in range(0,len(data["groups"]),4):
        h,z0,y,b,r=(data[k][i:i+4] for k in ("hidden","logits","gold","mask_bits","roles"))
        bs,t=y.shape
        z1=torch.matmul(h.reshape(-1,h.shape[-1]),weights[1:].transpose(-2,-1))
        z=torch.cat((z0.reshape(1,bs*t,-1),z1),dim=0)
        flat=y.flatten()
        target=flat[None].expand(len(ARMS),-1)
        full=F.cross_entropy(z.flatten(0,1),target.flatten(),reduction="none").reshape(len(ARMS),bs,t)
        select=r.flatten()>0
        logits=z[:,select,:]
        bounds=candidate_mask(b.flatten()[select],20)
        true=flat[select]
        node=(true[:,None]==IDS[None]).to(torch.int64).argmax(1)
        assert torch.equal(IDS[node],true)
        assert bounds.gather(1,node[:,None]).all()
        lp=torch.log_softmax(logits,dim=-1)
        allp=lp.exp()
        part=logits.index_select(-1,IDS).masked_fill(~bounds[None],float("-inf"))
        aux_log=torch.log_softmax(part,dim=-1)
        aux_p=aux_log.exp()
        yn=node[None,:,None].expand(len(ARMS),-1,-1)
        yt=true[None,:,None].expand(len(ARMS),-1,-1)
        truth_part=part.gather(-1,yn)
        ties=part.eq(truth_part)&(torch.arange(20)[None,None,:]<yn)
        rank=1+(part.gt(truth_part)|ties).sum(-1)
        probability=aux_p.gather(-1,yn).squeeze(-1)
        best,which=aux_p.max(dim=-1)
        p_legal=torch.logsumexp(lp.index_select(-1,IDS).masked_fill(~bounds[None],float("-inf")),dim=-1).exp()
        picked=dict(subset_ce=-aux_log.gather(-1,yn).squeeze(-1),vocab_ce=-lp.gather(-1,yt).squeeze(-1),
                    mass=p_legal,rank=rank,prediction=which,confidence=best,prob_gold=probability,
                    brier=aux_p.square().sum(-1)-2*probability+1,
                    vocab_brier=allp.square().sum(-1)-2*allp.gather(-1,yt).squeeze(-1)+1)
        for k,v in picked.items():
            assert torch.isfinite(v).all()
            out.setdefault(k,[]).append(v.numpy())
        for k,v in dict(group=np.repeat(data["groups"][i:i+4],t)[select.numpy()],
            roles=r.flatten()[select].numpy(),nlegal=bounds.sum(-1).numpy(),gold=node.numpy(),
            t=np.tile(np.arange(t),bs)[select.numpy()]).items():
            out.setdefault(k,[]).append(v)
        out.setdefault("full_415_ce",[]).append(full.mean(-1).numpy())
    values={k:np.concatenate(v,axis=1 if v[0].ndim==2 else 0) for k,v in out.items()}
    with (HERE/f"data/panel{panel}_{name}_predictions.npz").open("xb") as s:
        np.savez_compressed(s,**values)
    return values


def group_metric(data,arm,key,only_nontrivial=True):
    groups=sorted(set(data["group"]))
    values=[]
    for g in groups:
        slots=data["group"]==g
        if only_nontrivial:
            slots=slots&(data["nlegal"]>=2)
        roles=[]
        for r in (1,2):
            mask=slots&(data["roles"]==r)
            if mask.any():
                roles.append(data[key][arm,mask].mean())
        if roles:
            values.append(np.mean(roles))
    assert values
    return float(np.mean(values))


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    torch.set_num_threads(PLAN["cpu_training_threads"])
    assert not read(HERE/"data/set_audit.json")["errors"]
    assert read(HERE/"data/set_causality.json")["violations"]==0
    assert read(HERE/"data/gradient_tests.json")["zero_weight_exact"]
    man=read(HERE/"data/cache_manifest.json")
    assert man["strict_load"] and not man["bias"] and not man["tied"]
    assert sha(M1/"model.pt")==man["sha"]
    initial=torch.load(M1/"model.pt",map_location="cpu",weights_only=True)["head.weight"].contiguous()
    assert initial.shape==(183,512)
    weights={}
    tune={}
    dump("data/arms.json",ARMS)
    for panel in (1,2):
        weights[panel]=train(panel,initial)
        tune[panel]=evaluate(panel,"tune",weights[panel])
    ranking={}
    picked={}
    for family in ("L1","L2"):
        rows=[]
        for i,arm in enumerate(ARMS):
            if arm["family"]!=family:
                continue
            values=[group_metric(tune[p],i,"subset_ce") for p in (1,2)]
            rows.append(dict(arm=i,label=arm["label"],weight=arm["weight"],panel_ce=values,mean_ce=float(np.mean(values))))
        ranking[family]=rows
        picked[family]=min(rows,key=lambda x:(x["mean_ce"],x["weight"]))
    dump("data/tuning_selection.json",dict(source="80 validation groups, two train panels equally weighted",
        checked_before_confirm=True,ranking=ranking,picked=picked))
    # Confirm arrays are evaluated only after the selection lock exists.
    for panel in (1,2):
        evaluate(panel,f"confirm{panel}",weights[panel])
    print("PASS: 18 independent output heads, fixed weights selected and predictions saved",flush=True)


if __name__=="__main__":
    main()
