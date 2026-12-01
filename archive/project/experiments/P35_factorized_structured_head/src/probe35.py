"""Frozen-backbone head fitting, matched validation and causality checks."""
import argparse
import json
import time
from collections import defaultdict

import numpy as np
import torch
from torch.nn import functional as F

from heads35 import ARMS, Head, NODE_IDS, TAU_IDS
from features35 import selection
from syntax35 import DESIGN, HERE, VOCAB, read_records


def prepare(rows, cache):
    rows_encoded = []
    for row in rows:
        features = row["features"]
        size = len(features)
        legal = torch.zeros(size,len(VOCAB),dtype=torch.bool)
        for t,f in enumerate(features):
            legal[t,f["candidates"]] = True
        nodes = torch.zeros(len(NODE_IDS),cache[row["group"]][0].shape[-1])
        h, keys = cache[row["group"]]
        nodes[:len(keys)] = keys
        rows_encoded.append(dict(h=h,nodes=nodes,legal=legal,
                                 y=torch.tensor([f["id"] for f in features]),
                                 role=torch.tensor([f["role"] for f in features]),
                                 route=torch.tensor([f["route"] for f in features]),
                                 vis=torch.tensor([f["prefix"]["n"] for f in features]),
                                 choice=torch.tensor([[f["prefix"]["u"],f["prefix"]["v"]] for f in features]),
                                 group=row["group"]))
    return rows_encoded


def batch(rows):
    result = {k:torch.nn.utils.rnn.pad_sequence(
        [r[k] for r in rows],batch_first=True,padding_value=-100 if k=="y" else 0)
              for k in ("h","legal","y","role","route","vis","choice")}
    result["nodes"] = torch.stack([r["nodes"] for r in rows])
    return result


def predict(model,b):
    return model(b["h"],b["nodes"],b["route"],b["legal"],b["choice"],b["vis"])


@torch.inference_mode()
def causality(model, val, examples):
    mapping = {r["group"]:r for r in val}
    max_key, max_prediction, max_prefix = 0., 0., 0.
    allowed_same = True
    from constraints import Grammar, State
    from syntax35 import STOI, WINDOW, state_query
    grammar = Grammar(STOI)
    for item in examples:
        row = mapping[item["group"]]
        t = item["t"]
        ref, new = item["original"], item["mutated"]
        phase = []
        for stream in (ref,new):
            prefix = State(grammar)
            for idx in stream[1:t+1]:
                prefix.append(VOCAB[int(idx)])
            phase.append(state_query(prefix,WINDOW-t))
        allowed_same &= phase[0] == phase[1]
        allowed_same &= phase[0][0] == int(row["route"][t])
        allowed_same &= phase[0][1] == torch.where(row["legal"][t])[0].tolist()
        key_delta = (item["nodes"]-item["future_nodes"]).abs().max().item()
        max_key = max(max_key,key_delta)
        max_prefix = max(max_prefix,item["past_max"])
        answers = []
        for tag in ("","future_"):
            nodes = torch.zeros_like(row["nodes"])
            m = len(item[tag+"nodes"])
            nodes[:m] = item[tag+"nodes"]
            answers.append(model(item[tag+"h"].view(1,1,-1),nodes.unsqueeze(0),
                                 row["route"][t].view(1,1),row["legal"][t].view(1,1,-1),
                                 row["choice"][t].view(1,1,2),row["vis"][t].view(1,1)))
        max_prediction = max(max_prediction,(answers[0]-answers[1]).abs().max().item())
    return dict(queries=len(examples),max_key_error=max_key,max_prefix_hidden_error=max_prefix,
                max_prediction_error=max_prediction,allowed_same=allowed_same,
                passed=allowed_same and max(max_key,max_prediction,max_prefix)<=DESIGN["causal_atol"])


@torch.inference_mode()
def key_contract(model, val):
    row = next(r for r in val if (r["vis"] >= 3).any())
    t = next(t for t,val in enumerate(row["role"].tolist()) if val == 1 and row["vis"][t] >= 3)
    def run(nodes):
        return model(row["h"][t].view(1,1,-1),nodes.unsqueeze(0),
                     row["route"][t].view(1,1),row["legal"][t].view(1,1,-1),
                     row["choice"][t].view(1,1,2),row["vis"][t].view(1,1))[0,0]
    nodes = row["nodes"]
    other = nodes.clone()
    other[0], other[1] = nodes[1].clone(), nodes[0].clone()
    old,new = run(nodes),run(other)
    compare = old.clone()
    i,j=NODE_IDS[:2]
    compare[i],compare[j]=old[j].clone(),old[i].clone()
    return dict(change=(new-old).abs().max().item(),
                permutation_error=(new-compare).abs().max().item())


@torch.inference_mode()
def evaluate(model, rows, output):
    fields = defaultdict(list)
    aggregate = defaultdict(list)
    for begin in range(0,len(rows),8):
        selected=rows[begin:begin+8]
        b=batch(selected)
        z=predict(model,b)
        if not z.isfinite().all():
            raise RuntimeError("non-finite output")
        for k,r in enumerate(selected):
            size=len(r["y"])
            gt=r["y"]
            role=r["role"]
            zi=z[k,:size]
            legal=r["legal"]
            log=zi.log_softmax(dim=1)
            logc=zi.masked_fill(~legal,-torch.inf).log_softmax(dim=1)
            nll=-log.gather(1,gt[:,None]).flatten()
            nllc=-logc.gather(1,gt[:,None]).flatten()
            c0_pred=log.argmax(dim=1)
            c2_pred=logc.argmax(dim=1)
            fields["group"].extend([r["group"]]*size)
            for name, value in dict(y=gt,role=role,raw_pred=c0_pred,c2_pred=c2_pred,
                                    nll=nll,c2_nll=nllc,
                                    position=torch.arange(size)).items():
                fields[name].extend(value.tolist())
            top1=(c2_pred==gt)
            is_edge=role>0
            edge_correct=top1[is_edge].view(-1,3).all(dim=1)
            edge_nat=nll[is_edge].view(-1,3).sum(dim=1)
            edge_cond=nllc[is_edge].view(-1,3).sum(dim=1)
            output_row = dict(group=r["group"],tokens=size,token_correct=int((c0_pred==gt).sum()),
                              c2_token_correct=int(top1.sum()),seq_nll=nll.sum().item(),
                              seq_c2_nll=nllc.sum().item(),n_edges=len(edge_correct),
                              edge_correct=int(edge_correct.sum()),edge_nll=edge_nat.sum().item(),
                              edge_c2_nll=edge_cond.sum().item())
            ranks=torch.zeros(size,dtype=torch.long)
            support=torch.zeros(size,dtype=torch.long)
            role_nll=torch.zeros(size)
            brier=torch.zeros(size)
            role_pred=torch.full((size,),-1,dtype=torch.long)
            true_prob=torch.zeros(size)
            active_logits={}
            for item,ids,name in ((1,NODE_IDS,"U"),(2,NODE_IDS,"V"),(3,TAU_IDS,"tau")):
                take=role==item
                acc=legal[take][:,ids]
                cond=zi[take][:,ids].masked_fill(~acc,-torch.inf).log_softmax(dim=1)
                truth=(gt[take,None] == torch.tensor(ids)[None,:]).to(torch.int64).argmax(dim=1)
                true=cond.gather(1,truth[:,None]).flatten()
                probs=cond.exp()
                order=cond.argsort(dim=1,descending=True,stable=True)
                rank=(order==truth[:,None]).to(torch.long).argmax(dim=1)+1
                ranks[take]=rank
                support[take]=acc.sum(dim=1)
                role_nll[take]=-true
                role_pred[take]=torch.tensor(ids)[order[:,0]]
                true_prob[take]=true.exp()
                brier[take]=(probs-F.one_hot(truth,len(ids))).square().sum(dim=1)
                specs={"all":take} if item==3 else {
                    "all":take,"1":take&(support==1),"2-4":take&(support>=2)&(support<=4),
                    "5-8":take&(support>=5)&(support<=8),"9+":take&(support>=9)}
                for bin_name, valid in specs.items():
                    tag=f"{name}:{bin_name}"
                    output_row[tag]=[int(valid.sum()),int((ranks[valid]==1).sum()),
                                     int((ranks[valid]<=5).sum()),float(role_nll[valid].sum()),
                                     float(ranks[valid].float().reciprocal().sum()),float(brier[valid].sum())]
                active_logits[name]=(cond.numpy(),np.where(take.numpy())[0])
                if item==3:
                    aggregate["true_tau"].extend(truth.tolist())
                    aggregate["pred_tau"].extend(order[:,0].tolist())
            for label,(score,index) in active_logits.items():
                lists=aggregate[label+"_prob"]
                lists.append(np.exp(score))
                aggregate[label+"_group"].extend([r["group"]]*len(index))
                aggregate[label+"_pos"].extend(index)
            for name, val in dict(rank=ranks,support=support,role_nll=role_nll,brier=brier,
                                  role_pred=role_pred,true_role_probability=true_prob).items():
                fields[name].extend(val.tolist())
            aggregate["summary"].append(output_row)
    np.savez_compressed(output/"predictions.npz",**{k:np.asarray(v) for k,v in fields.items()},
                        **{k:np.concatenate(v) if k.endswith("_prob") else np.asarray(v)
                           for k,v in aggregate.items() if k!="summary"})
    confusion = np.zeros((len(TAU_IDS),len(TAU_IDS)),dtype=np.int64)
    np.add.at(confusion,(aggregate["true_tau"],aggregate["pred_tau"]),1)
    (output/"groups.json").write_text(json.dumps(aggregate["summary"],allow_nan=False)+"\n")
    (output/"tau_confusion.json").write_text(json.dumps(
        {"labels":[VOCAB[i] for i in TAU_IDS],"counts":confusion.tolist()},indent=2)+"\n")


def run(seed,threads):
    torch.set_num_threads(threads)
    start=time.monotonic()
    c=HERE/"cache"/str(seed)
    material=torch.load(c/"model_head_and_causality.pt",map_location="cpu",weights_only=True)
    train=prepare(selection(read_records("train")),torch.load(c/"train.pt",map_location="cpu",weights_only=True))
    val=prepare(read_records("val"),torch.load(c/"val.pt",map_location="cpu",weights_only=True))
    rng=np.random.default_rng(DESIGN["optimization_seed"])
    bs=DESIGN["batch_size"]
    batches=[]
    for _ in range((DESIGN["training_updates"]*bs+len(train)-1)//len(train)):
        perm=rng.permutation(len(train))
        batches.extend(perm[i:i+bs].tolist() for i in range(0,len(perm),bs))
    batches=batches[:DESIGN["training_updates"]]
    root=HERE/"runs"/str(seed)
    root.mkdir(exist_ok=False)
    (root/"training_schedule.json").write_text(json.dumps([[train[i]["group"] for i in inds] for inds in batches])+"\n")
    for arm in ARMS:
        arm_start=time.monotonic()
        torch.manual_seed(DESIGN["optimization_seed"])
        head=Head(arm,material["weight"])
        params=list(head.parameters())
        updates=[]
        if params:
            opt=torch.optim.AdamW(params,lr=DESIGN["learning_rate"],weight_decay=0.01)
            for inds in batches:
                b=batch([train[i] for i in inds])
                z=predict(head,b)
                loss=F.cross_entropy(z.flatten(0,1),b["y"].flatten())
                if not torch.isfinite(loss):
                    raise RuntimeError(f"{arm} loss is non-finite")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                updates.append(dict(nll=loss.item(),supervised_tokens=int((b["y"]!=-100).sum()),
                                    U=int((b["role"]==1).sum()),V=int((b["role"]==2).sum()),
                                    tau=int((b["role"]==3).sum())))
        output=root/arm
        output.mkdir()
        torch.save({k:p.detach() for k,p in head.named_parameters()},output/"head.pt")
        profile=dict(seed=seed,arm=arm,params=sum(p.numel() for p in params),
                     updates=len(updates),history=updates)
        head.eval()
        profile["causality"]=causality(head,val,material["future"])
        profile["node_key_swap"]=key_contract(head,val)
        evaluate(head,val,output)
        profile["seconds"]=time.monotonic()-arm_start
        (output/"receipt.json").write_text(json.dumps(profile,indent=2,allow_nan=False)+"\n")
        print(seed,arm,profile["params"],profile["seconds"],flush=True)
    print(f"{seed} complete, {time.monotonic()-start:.3f} seconds",flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("seed",type=int,choices=DESIGN["checkpoint_seeds"])
    ap.add_argument("--threads",type=int,default=4)
    args=ap.parse_args()
    run(args.seed,args.threads)
