"""Create negative labels from a frozen M1, with train-only teacher-forcing and rollouts."""
import argparse
from collections import Counter
import os
import time

import numpy as np
import torch

from constraints import Grammar
from core import vocab_for
from infer import filtered
from kv import KVDecoder
from model24 import data, groups, load_m1
from training_objectives import genuine_targets

from common25 import CFG, HERE, save_rows, write
from negative25 import scan_gold, sequence_label

UL=CFG["ul"]
TASK=CFG["initial_task"]


def model_pool(seed):
    model,info=load_m1(TASK,seed)
    return model.eval(),info,Grammar(vocab_for(TASK,seed))


def real_data(seed):
    train=data("train",TASK,seed)
    eos=vocab_for(TASK,seed)["<"]
    return train,genuine_targets(train[1],eos).sum(1).tolist()


@torch.inference_mode()
def top_labels(model, grammar, tensors, lengths, rows, seed):
    result=[]
    aggregate=Counter()
    device=next(model.parameters()).device
    group=groups("train")
    for start in range(0,len(rows),32):
        indexes=rows[start:start+32]
        x,y,p,s=(item[indexes].to(device) for item in tensors)
        width=max(lengths[i] for i in indexes)
        log=model(x[:,:width],prop=p,sym=s)[0]
        probabilities,toks=log.float().softmax(-1).topk(UL["top_k"],dim=-1)
        truth,probs,top=y.cpu().numpy(),probabilities.cpu().numpy(),toks.cpu().numpy()
        for j,row in enumerate(indexes):
            n=lengths[row]
            rng=np.random.default_rng(CFG["certificate_seed"]+seed*10000+row)
            received,total=scan_gold(grammar,truth[j,:n],top[j,:n],probs[j,:n],rng,UL["cap_per_row"])
            result.append(dict(row=int(row),group=group[row],tokens=n,selected=received))
            aggregate.update(total)
    groups_with_neg=sum(bool(r["selected"]) for r in result)
    return result,dict(groups=len(rows),positions=sum(r["tokens"] for r in result),
                      labelled_positions=sum(len(r["selected"]) for r in result),
                      groups_with_label=groups_with_neg,labels_by_reason=dict(Counter(
                       c["reason"] for r in result for c in r["selected"])),
                      random_by_reason=dict(Counter(c["random_reason"] for r in result for c in r["selected"])),
                      top8_by_reason=dict(aggregate),false_gold_positives=0)


@torch.inference_mode()
def completions(model, grammar, tensors, lengths, seed):
    groups_ = groups("train")
    eligible=[i for i,n in enumerate(lengths) if n>=UL["prefix_rollout"]+9]
    use=np.random.default_rng(CFG["certificate_seed"]).choice(eligible,UL["rollouts_per_seed"],False).tolist()
    device=next(model.parameters()).device
    generator=torch.Generator(device=device).manual_seed(CFG["certificate_seed"]+seed)
    eos=grammar.stoi["<"]
    before=UL["prefix_rollout"]
    result=[]
    checks=[]
    for start in range(0,len(use),16):
        ids=use[start:start+16]
        x,_,p,s=(values[ids].to(device) for values in tensors)
        tokens=x[:,:before+1].contiguous()
        wrapper=KVDecoder(model)
        for i in range(tokens.shape[1]):
            prediction=wrapper(tokens[:,:i+1],p,s)[0]
        if start==0:
            error=(prediction[:,-1]-model(tokens,prop=p,sym=s)[0][:,-1]).abs().max().item()
            assert error<=1e-4,error
            checks.append(error)
        ended=torch.zeros(len(ids),dtype=torch.bool,device=device)
        for step in range(before,415):
            prob=filtered(prediction[:,-1].float()/.9,50,.9).softmax(-1)
            picked=torch.multinomial(prob,1,generator=generator)
            picked.masked_fill_(ended[:,None],eos)
            tokens=torch.cat((tokens,picked),dim=-1)
            ended|=picked[:,0].eq(eos)
            if bool(ended.all()) or step==414:
                break
            prediction=wrapper(tokens,p,s)[0]
        for i,record in enumerate(tokens[:,1:].cpu().tolist()):
            eos_seen=eos in record
            logical=record[:record.index(eos)+1] if eos_seen else record
            label=sequence_label(grammar,logical,before)
            body=logical[:-1] if eos_seen else logical
            text=" ".join(grammar.itos[j] for j in body)
            try:
                native=grammar.native(text)
            except Exception:
                native=False
            result.append(dict(row=ids[i],group=groups_[ids[i]],prefix=before,body=logical,
                slices=text,eos=eos_seen,native_graph=bool(native),negative=label))
    result_type=Counter(row["negative"]["reason"] for row in result if row["negative"])
    return result,dict(total=len(result),with_eos=sum(r["eos"] for r in result),
        native_accepted=sum(r["native_graph"] for r in result),localized=sum(r["negative"] is not None for r in result),
        reason_counts=dict(result_type),kv_max_error=max(checks),unlocalized_nonaccepted=sum(
                      not r["native_graph"] and r["negative"] is None for r in result))


def main():
    arg=argparse.ArgumentParser()
    arg.add_argument("--route",choices=("cpu","full"),required=True)
    arg.add_argument("--seed",type=int,choices=(42,43,44),required=True)
    opts=arg.parse_args()
    seed=opts.seed
    torch.set_num_threads(4)
    stamp=time.monotonic()
    model, identity, grammar=model_pool(seed)
    tensors,lengths=real_data(seed)
    if opts.route=="cpu":
        assert os.environ["CUDA_VISIBLE_DEVICES"]==""
        subset=np.random.default_rng(CFG["certificate_seed"]).choice(len(lengths),128,False).tolist()
        rows,stat=top_labels(model,grammar,tensors,lengths,subset,seed)
        rollout,rs=completions(model,grammar,tensors,lengths,seed)
        save_rows(HERE/"data"/f"negatives_cpu_{seed}.jsonl",rows)
        save_rows(HERE/"data"/f"rollouts_cpu_{seed}.jsonl",rollout)
        write(HERE/"data"/f"negative_cpu_{seed}.json",dict(top=stat,rollout=rs,model=identity,
                     seconds=time.monotonic()-stamp))
        print(seed,stat,rs,flush=True)
    else:
        raise RuntimeError("Full teacher scoring is part of the guarded pilot")


if __name__=="__main__":
    main()
