"""Group-held-out, frozen-M1 representation probe with equal view exposure."""
from argparse import ArgumentParser
from collections import Counter
import csv
from itertools import combinations
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

from common import DESIGN,HERE,PROPERTIES,digest,load,read_lines,records,seed,write

ORDER=("C1_augmentation","C2_InfoNCE","C3_joint")


def embeddings(pairs):
    needed={(r["group"],i) for r in pairs for i in r["views"]}
    manifest=load(HERE/"data/embedding_manifest.json")
    result={}
    for item in manifest["files"]:
        path=HERE/item["path"]
        assert digest(path)==item["sha256"]
        with np.load(path,allow_pickle=False) as slab:
            for i,(group,view) in enumerate(zip(slab["group"],slab["view_id"],strict=True)):
                key=str(group),int(view)
                if key in needed:
                    assert key not in result
                    result[key]=tuple(slab[x][i] for x in ("mean","eos","eos_ok"))
    assert result.keys()==needed
    return result


def pack(pairs,out,all_rows,pool):
    good=[(r,i) for r in pairs for i in r["views"]]
    key=0 if pool=="mean" else 1
    array=np.stack([out[(r["group"],i)][key] for r,i in good]).reshape(len(pairs),2,-1)
    labels=np.array([[float(all_rows[r["group"]][p]) for p in PROPERTIES] for r in pairs],dtype=np.float32)
    reduced=np.asarray([r["reduced_formula"] for r in pairs])
    codes=np.asarray(["-".join(r["elements"]) for r in pairs])
    groups=np.asarray([r["group"] for r in pairs])
    assert np.isfinite(array).all() and array.shape[-1]==512
    assert len(set(groups))==len(groups)
    return array,labels,reduced,codes,groups


def normalized(x):
    norm=np.linalg.norm(x,axis=-1,keepdims=True)
    return x/np.maximum(norm,np.finfo(np.float32).eps)


def orders(n,random_seed):
    rng=np.random.default_rng(random_seed)
    return [rng.choice(n,size=min(n,DESIGN["probe_batch"]),replace=False)
            for _ in range(DESIGN["probe_steps"])]


def info_nce(projected,formula):
    first,second=F.normalize(projected,p=2,dim=-1).unbind(1)
    similarities=first@second.T/DESIGN["probe_temperature"]
    valid=torch.from_numpy(formula[:,None]!=formula[None,:])
    valid.fill_diagonal_(True)
    similarities=similarities.masked_fill(~valid, float("-inf"))
    y=torch.arange(len(formula))
    return (F.cross_entropy(similarities,y)+F.cross_entropy(similarities.T,y))/2


def fit_probe(train, y, comps, test, schedule, name, init_seed):
    torch.random.default_generator.manual_seed(init_seed)
    dims=DESIGN["probe_projection_dim"]
    projector=nn.Linear(train.shape[-1],dims,bias=False)
    readout=nn.Linear(dims,2)
    opt=torch.optim.AdamW([*projector.parameters(),*readout.parameters()],
                          lr=DESIGN["probe_lr"],weight_decay=DESIGN["probe_weight_decay"])
    x0,x1=torch.from_numpy(train),torch.from_numpy(test)
    labels=torch.from_numpy(y)
    training=[]
    for rows in schedule:
        opt.zero_grad(set_to_none=True)
        z=projector(x0[rows])
        pred=readout(z)
        supervised=F.mse_loss(pred,labels[rows,None,:].expand_as(pred))
        contrastive=info_nce(z,comps[rows])
        if name=="C1_augmentation":
            total=supervised
        elif name=="C2_InfoNCE":
            total=contrastive
        elif name=="C3_joint":
            total=supervised+DESIGN["probe_lambda"]*contrastive
        else:
            raise ValueError(name)
        assert torch.isfinite(total)
        total.backward()
        opt.step()
        training.append(dict(total=float(total.detach()),prop=float(supervised.detach()),
                             contrastive=float(contrastive.detach())))
    with torch.inference_mode():
        train_embed=projector(x0).numpy()
        heldout_embed=projector(x1).numpy()
    return train_embed,heldout_embed,training


def rank_lists(scores,negative_mask):
    rank=[]
    for i in range(len(scores)):
        allow=negative_mask[i]
        active=scores[i,allow]
        if not active.size:
            rank.append(None)
            continue
        gold=scores[i,i]
        # Average rank on ties keeps equal chemistry descriptors from getting credit.
        rank.append(1.+float((active>gold+1e-8).sum())+.5*float((np.abs(active-gold)<=1e-8).sum()))
    return rank


def effective_rank(z):
    a=z.reshape(-1,z.shape[-1]).astype(np.float64)
    singular=np.linalg.svd(a-a.mean(0),compute_uv=False)
    variance=singular**2
    if variance.sum()==0:
        return 0.
    dist=variance[variance>0]/variance.sum()
    return float(np.exp(-(dist*np.log(dist)).sum()))


def evaluate(train,test,labels_train,labels_val,comps,elsets,groups):
    a,b=np.moveaxis(normalized(test),1,0)
    score=a@b.T
    can=comps[:,None]!=comps[None,:]
    hard=can&(elsets[:,None]==elsets[None,:])
    rank_ab,rank_ba=rank_lists(score,can),rank_lists(score.T,can)
    hard_ab,hard_ba=rank_lists(score,hard),rank_lists(score.T,hard)
    assert all(x is not None for x in rank_ab+rank_ba)
    success={int(k):(100*(np.array(rank_ab)<=k).astype(float)+100*(np.array(rank_ba)<=k).astype(float))/2
             for k in (1,5,10)}
    hard_success=np.array([50.*((a<=1)+(b<=1)) if a is not None and b is not None else np.nan
                           for a,b in zip(hard_ab,hard_ba,strict=True)])
    prop=Ridge(alpha=1)
    prop.fit(train.reshape(-1,train.shape[-1]),np.repeat(labels_train,2,axis=0))
    predictions=prop.predict(test.reshape(-1,test.shape[-1])).reshape(len(test),2,-1)
    errors=np.abs(predictions-labels_val[:,None,:]).mean(axis=1)
    gaps=np.abs(predictions[:,0]-predictions[:,1])
    pos=np.diag(score)
    hard_neg=score[hard]
    neg=score[can]
    neg_per_group=np.divide(np.where(can,score,0).sum(1),can.sum(1))
    stat=dict(
        groups=len(score),r1=float(success[1].mean()),r5=float(success[5].mean()),r10=float(success[10].mean()),
        positive=float(pos.mean()),negative=float(neg_per_group.mean()),
        positive_minus_negative=float(np.mean(pos-neg_per_group)),rank_effective=effective_rank(test),
        hard_groups=int(np.isfinite(hard_success).sum()),
        hard_r1=float(np.nanmean(hard_success)) if np.isfinite(hard_success).any() else None,
        mae=dict(zip(PROPERTIES,errors.mean(0).tolist(),strict=True)),
        cross_view_probe_gap=dict(zip(PROPERTIES,gaps.mean(0).tolist(),strict=True)),
        negative_pairs=int(len(neg)),hard_negative_pairs=int(len(hard_neg)),
        equivalence_roc_auc=float(roc_auc_score(np.r_[np.ones(len(pos)),np.zeros(len(neg))],np.r_[pos,neg])),
    )
    rows=[]
    for i,group in enumerate(groups):
        rows.append(dict(group=str(group),rank_q_gallery=rank_ab[i],rank_g_query=rank_ba[i],
                         r1=float(success[1][i]),hard_r1=float(hard_success[i]) if np.isfinite(hard_success[i]) else None,
                         positive=float(pos[i]),negative_mean=float(neg_per_group[i]),
                         eform_abs=float(errors[i,0]),bandgap_abs=float(errors[i,1]),
                         negatives=int(can[i].sum()),hard_negatives=int(hard[i].sum())))
    return stat,rows


def text_desc(pair_rows,view_lookup,encoding):
    voc=sorted({word for pair in pair_rows for i in pair["views"] for word in view_lookup[(pair["group"],i)].split()})
    vindex={k:i for i,k in enumerate(voc)}
    symbols=sorted({element for group in pair_rows for element in group["elements"]})
    elem_index={k:i for i,k in enumerate(symbols)}
    common=[]
    order=[]
    for r in pair_rows:
        row=[]
        order_row=[]
        for i in r["views"]:
            terms=view_lookup[(r["group"],i)].split()
            bag=np.zeros(len(voc),dtype=np.float32)
            for term,n in Counter(terms).items():
                bag[vindex[term]]=n
            formula=np.zeros(len(symbols),dtype=np.float32)
            for element,n in Counter(t for t in terms if t in elem_index).items():
                formula[elem_index[element]]=n
            row.append(formula)
            order_row.append(bag)
        common.append(row)
        order.append(order_row)
    return {"composition_only":np.asarray(common),"token_histogram":np.asarray(order)}


def bootstrap(vals):
    rng=np.random.default_rng(DESIGN["bootstrap_seed"])
    n=len(vals)
    assert n
    inds=rng.integers(0,n,(DESIGN["bootstrap_repetitions"],n))
    low,high=np.quantile(np.asarray(vals)[inds].mean(1),[.025,.975])
    return dict(delta=float(np.mean(vals)),ci95=[float(low),float(high)],groups=n)


def contrasts(predict):
    out={}
    for left,right in (("C3_joint","C1_augmentation"),("C2_InfoNCE","C1_augmentation"),
                       ("C3_joint","C0_frozen_M1"),("C3_joint","composition_only")):
        l=predict[left]
        r=predict[right]
        compare={}
        for m in ("r1","hard_r1","eform_abs","bandgap_abs","positive"):
            assert all(x["group"]==y["group"] for rep in range(len(l))
                       for x,y in zip(l[rep],r[min(rep,len(r)-1)],strict=True))
            deltas=[]
            for a_side,b_side in zip(zip(*l,strict=True),zip(*r,strict=True),strict=True):
                aa=[i[m] for i in a_side]
                bb=[i[m] for i in b_side]
                if all(x is not None for x in aa+bb):
                    deltas.append(float(np.mean(aa)-np.mean(bb)))
            compare[m]=bootstrap(deltas) if deltas else None
        compare["per_seed_r1"]=[float(np.mean([x["r1"]-y["r1"] for x,y in zip(l[j],r[min(j,len(r)-1)],strict=True)]))
                                for j in range(len(l))]
        out[f"{left}_minus_{right}"]=compare
    return out


def run(pool,pairs,cache,all_rows,view_lookup,encoding):
    train_list=[r for r in pairs["train"] if pool=="mean" or all(cache[(r["group"],i)][2] for i in r["views"])]
    val_list=[r for r in pairs["val"] if pool=="mean" or all(cache[(r["group"],i)][2] for i in r["views"])]
    tr,y,c_tr,_,_ =pack(train_list,cache,all_rows,pool)
    ev,l,c_ev,elsets,g=pack(val_list,cache,all_rows,pool)
    stats={}
    metrics={}
    records_out=[]
    training={}
    tables=text_desc(train_list+val_list,view_lookup,encoding)
    default={"C0_frozen_M1":(tr,ev),
             **{k:(v[:len(tr)],v[len(tr):]) for k,v in tables.items()}}

    def collect(name,init_seed,train_eval,val_eval):
        stat,entries=evaluate(train_eval,val_eval,y,l,c_ev,elsets,g)
        stats.setdefault(name,[]).append(dict(init_seed=init_seed,**stat))
        metrics.setdefault(name,[]).append(entries)
        records_out.extend(dict(pool=pool,arm=name,seed=init_seed,**x) for x in entries)

    for name,(learn,test) in default.items():
        collect(name,None,learn,test)
    center=tr.mean((0,1))
    scale=np.maximum(tr.std((0,1)),1e-5)
    y_std=(y-y.mean(0))/np.maximum(y.std(0),1e-5)
    for init_seed in DESIGN["probe_seeds"]:
        schedule=orders(len(tr),init_seed)
        for name in ORDER:
            tr_rep,ev_rep,hist=fit_probe((tr-center)/scale,y_std,c_tr,(ev-center)/scale,
                                        schedule,name,init_seed)
            training[f"{init_seed}/{name}"]=hist
            collect(name,init_seed,tr_rep,ev_rep)
    return (dict(n_train=len(tr),n_val=len(ev),stats=stats,contrasts=contrasts(metrics),
                 training=training),records_out)


def main():
    parser=ArgumentParser()
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    suffix="_pilot" if args.pilot else ""
    torch.set_num_threads(3)
    assert not torch.cuda.is_initialized()
    begin=time.monotonic()
    all_rows=records()
    pairs=load(HERE/f"data/pair_manifest{suffix}.json")
    encode=read_lines("data/encoding.jsonl")
    view_lookup={(g["group"],v["view_id"]):v["slices"] for g in encode for v in g["views"]}
    all_pairs=[*pairs["train"],*pairs["val"]]
    cache=embeddings(all_pairs)
    out={}
    predictions=[]
    for pool in ("mean","eos"):
        out[pool],rows=run(pool,pairs,cache,all_rows,view_lookup,encode)
        predictions.extend(rows)
        print(f"{pool}: {len(pairs['train'])} train groups, {len(pairs['val'])} val groups, {time.monotonic()-begin:.1f}s",flush=True)
    with (HERE/f"data/probe_group_results{suffix}.csv").open("x",newline="") as output:
        writer=csv.DictWriter(output,fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    out["time_s"]=time.monotonic()-begin
    write(f"data/probes{suffix}.json",out)
    assert not torch.cuda.is_initialized()


if __name__=="__main__":
    main()
