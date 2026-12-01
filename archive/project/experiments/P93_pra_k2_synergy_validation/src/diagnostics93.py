"""Read frozen checkpoints on CPU and retain per-reference candidate and probability evidence."""
from concurrent.futures import ProcessPoolExecutor
from math import sqrt
from pathlib import Path
import os
import sys

import numpy as np
import torch
from torch.nn import functional as F

from prep import ARMS, P92, ROOT, SEEDS, dump, read, sha, uid
from combination import build
from data45 import ROLES, START_SHA, STOI
from models92 import full_state
from probability86 import groups

BINS = ((0, 32, "0–32"), (33, 64, "33–64"), (65, 96, "65–96"), (97, 128, "97–128"),
        (129, 415, ">128"), (97, 415, ">96"))
NODE_IDS = torch.tensor([STOI[str(i)] for i in range(20)])
INDEX_BY_TOKEN = torch.full((len(STOI),), -1)
INDEX_BY_TOKEN[NODE_IDS] = torch.arange(len(NODE_IDS))


def load_case(seed, arm, historical):
    run=(P92 if historical else ROOT)/"runs"/str(seed)
    p=read(run/"manifests/input_identity.json")
    path=Path(p["validation_path"])
    assert sha(path)==p["validation_sha256"]
    val=read(path)
    owners=read(run/"manifests/test_owners.json")
    if historical:
        selected=owners["selected"][arm]
        old=read(run/"manifests/heldout_PRA.json")
        rows={r["group"]:r for r in val}
        val=[rows[k] for k in old["group_ids"]]
    else:
        selected=owners[arm]
        val=sorted(val,key=lambda r:uid(seed,"held-reference",r["group"]))[:128]
    spec=read(run/"test/configs/cases.json")[selected]
    file=Path(spec["path"])
    assert sha(file)==spec["sha256"]
    model=build(arm,seed)
    if spec["method"]!="Frozen":
        q=torch.load(file,map_location="cpu",weights_only=True)
        assert (q["seed"],q["arm"],q["step"],q["source_sha256"])==(seed,arm,spec["step"],START_SHA)
        model.load_state_dict(q["model"],strict=True)
    elif hasattr(model.base,"enabled"):
        model.base.enabled=False
    return val, model.base.eval(), spec, run, selected


def mean(a):
    ar=np.asarray(a)
    return float(ar.mean(dtype=np.float64)) if len(ar) else None


def summarize(out, sel):
    result={"n":int(sel.sum())}
    for k in ("top1","top3","unaddressable","non_index","rejected","raw_probability","legal_mass","legal_rank","legal_probability",
              "pointer_top1","pointer_top3","pointer_entropy","pointer_norm","pair_cos","gate","off_probability","perm_probability","swapped_nll"):
        if k in out:
            result[k]=mean(out[k][sel])
    return result


@torch.inference_mode()
def job(seed_arm):
    seed,arm,historical=seed_arm
    torch.set_num_threads(2)
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    val,net,ckpt,run,selected=load_case(seed,arm,historical)
    pointer=hasattr(net,"structure") and net.enabled
    output={}
    tags={}
    handles=[]
    if pointer:
        def hook(key):
            def capture(_,__,out):
                tags[key]=out.detach().float()
            return capture
        for key in ("key","query","gate"):
            handles.append(getattr(net.structure,key).register_forward_hook(hook(key)))
        handles.append(net.head.register_forward_hook(hook("raw")))
    total_nll=swap_nll=tot=0
    for i,(x,y,p,s,legal,role,_,_) in enumerate(groups(val)):
        tags.clear()
        logits=net(x,prop=p,sym=s)[0].float()
        recorded=tags.copy()
        prop_swap=p.roll(1,0)
        alternative=net(x,prop=prop_swap,sym=s)[0].float()
        active=y>=0
        total_nll+=float(F.cross_entropy(logits[active],y[active],reduction="sum"))
        swap_nll+=float(F.cross_entropy(alternative[active],y[active],reduction="sum"))
        tot+=int(active.sum())
        roles=torch.from_numpy(role)
        mask=roles.eq(ROLES.index("U"))|roles.eq(ROLES.index("V"))
        b,t=torch.where(mask)
        target=y[b,t]
        index=INDEX_BY_TOKEN[target]
        assert index.ge(0).all()
        declarations=torch.full((len(x),20),-1)
        for j in range(len(x)):
            decl=torch.where(roles[j]==ROLES.index("NODE"))[0]+1
            declarations[j,:len(decl)]=decl
        declared=declarations[b,index]
        gap=t-declared
        assert (declared>=0).all() and gap.ge(0).all()
        node_count=(declarations[b].ge(0)&declarations[b].le(t[:,None])).sum(-1)
        pred=logits[b,t]
        probs=pred.softmax(-1)
        allowed=legal[b,t]
        legal_gold=allowed.gather(-1,target[:,None]).squeeze(-1)
        keep=pred.masked_fill(~allowed,-torch.inf)
        loc=torch.arange(len(b))
        pred_id=pred.argmax(-1)
        idx=INDEX_BY_TOKEN[pred_id]
        values=dict(structure=b+i*8,position=t,target=target,reference_index=index,declaration_position=declared,gap=gap,
                    candidate_count=node_count,declarations=declarations[b],C2_legal=allowed,top1=pred_id.eq(target),
                    top3=pred.topk(3).indices.eq(target[:,None]).any(-1),rejected=~allowed[loc,pred_id],
                    unaddressable=(idx>=node_count),non_index=idx.lt(0),
                    raw_probability=probs[loc,target],legal_mass=(probs*allowed).sum(-1),
                    legal_rank=torch.where(legal_gold,1+(keep>keep[loc,target,None]).sum(-1),0),
                    legal_probability=torch.where(legal_gold,keep.softmax(-1)[loc,target],0.),
                    swapped_nll=-alternative[b,t].log_softmax(-1)[loc,target])
        if pointer:
            native=full_state(x,net.roles,net.endpoint,net.periods)
            assert native["n"][b,t].eq(node_count).all()
            route=native["good"][b,t]&native["phase"][b,t].ne(2)
            assert route.all()
            query=recorded["query"][b,t]
            keys=recorded["key"][b]
            available=torch.arange(20)[None,:]<node_count[:,None]
            logits_p=(keys*query[:,None,:]).sum(-1)/sqrt(query.size(-1))
            dist=logits_p.masked_fill(~available,-torch.inf).softmax(-1)
            active_top=(dist.topk(3).indices.eq(index[:,None]) & (dist.topk(3).values>0)).any(-1)
            gate=recorded["gate"][b,t,0].sigmoid()
            base=recorded["raw"][b,t].softmax(-1)
            recovered=base*(1-gate[:,None])
            recovered[:,NODE_IDS]+=dist*gate[:,None]
            assert torch.allclose(probs,recovered,atol=2e-6,rtol=3e-5)
            reverse=(node_count[:,None]-1-torch.arange(20)[None,:]).clamp_min(0)
            original_target=dist[loc,index]
            permuted_target=dist.gather(-1,reverse)[loc,index]
            norms=keys.norm(dim=-1)
            normed=F.normalize(keys,dim=-1)
            cosine=(normed*normed[loc,index,None]).sum(-1)
            different=available & ~torch.arange(20)[None,:].eq(index[:,None])
            pair=(cosine*different).sum(-1)/different.sum(-1).clamp_min(1)
            pair.masked_fill_(node_count<2,0)
            values.update(pointer_candidates=available,pointer_distribution=dist,pointer_top1=dist.argmax(-1).eq(index),
                          pointer_top3=active_top,pointer_entropy=-(dist*dist.clamp_min(1e-30).log()).sum(-1),
                          pointer_norm=norms[loc,index],pair_cos=pair,gate=gate,off_probability=base[loc,target],
                          perm_probability=probs[loc,target]+gate*(permuted_target-original_target))
        for k,z in values.items():
            output.setdefault(k,[]).append(z.numpy())
    for h in handles:
        h.remove()
    arrays={name:np.concatenate(x) for name,x in output.items()}
    dest=ROOT/"manifests"/"references"/str(seed)
    dest.mkdir(exist_ok=True,parents=True)
    path=dest/f"{arm}.npz"
    np.savez_compressed(path,**arrays)
    distance={name:summarize(arrays,(arrays["gap"]>=a)&(arrays["gap"]<=b)) for a,b,name in BINS}
    nodes={name:summarize(arrays,(arrays["candidate_count"]>=a)&(arrays["candidate_count"]<=b))
           for a,b,name in ((1,5,"1–5"),(6,10,"6–10"),(11,15,"11–15"),(16,20,"16–20"))}
    decl={name:summarize(arrays,(arrays["declaration_position"]>=a)&(arrays["declaration_position"]<=b))
          for a,b,name in ((0,6,"0–6"),(7,11,"7–11"),(12,16,"12–16"),(17,415,"≥17"))}
    macro=summarize(arrays,np.ones(len(arrays["gap"]),dtype=bool))
    traces=[]
    for f in sorted((run/"test"/"generation"/selected).glob("block_*.json")):
        traces.extend(read(f)["records"])
    out=dict(seed=seed,arm=arm,weight_sha=ckpt["sha256"],file_sha=sha(path),rows=[r["group"] for r in val],
             distance=distance,node_sizes=nodes,declaration_position=decl,overall=macro,reference_population=len(macro) and macro["n"],
             condition_swap=dict(original_nll=total_nll/tot,swap_nll=swap_nll/tot,delta=(swap_nll-total_nll)/tot,tokens=tot),
             c2=dict(requests=len(traces),mask_steps=sum(q.get("masked_steps",0) for q in traces),
                     rejected_top1=sum(q.get("changed_top_choice",0) for q in traces),dead=sum(q.get("dead_step") is not None for q in traces)))
    dump(dest/f"{arm}.json",out)
    print("REFERENCE",seed,arm,macro["n"],flush=True)


def masks():
    import core82
    from data45 import batch
    for seed in SEEDS:
        dest=ROOT/"runs"/str(seed)/"manifests"
        core82.OUT=dest.parent
        tape,lock=core82.tape(20000,seed)
        lookup=np.concatenate([batch([r])[1].ne(-100).sum(1).numpy() for r in core82.rows(20000)])
        t1=lookup[tape]
        t2=np.maximum(t1-1,0)
        p=dest/"training_label_masks.npz"
        n=415
        np.savez_compressed(p,t1_length=t1,t2_length=t2,tape_indices=tape,
                           t1_mask=np.packbits(np.arange(n)[None,None,:]<t1[:,:,None],axis=-1),
                           t2_mask=np.packbits(np.arange(n-1)[None,None,:]<t2[:,:,None],axis=-1))
        dump(dest/"training_label_masks.json",dict(sha256=sha(p),encoding="np.packbits with big bitorder; t+1 [0,415), t+2 [0,414)",
              axes=["update","example","prediction_anchor_bit"],tape_sha256=lock["tape_sha256"]))
        print("MASKS",seed,flush=True)


if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="masks":
        masks()
    else:
        tasks=[(9201,a,True) for a in ("MLE","K2","PRA")] if mode=="history" else [
               (s,a,False) for s in SEEDS if mode=="all" or int(mode)==s for a in ARMS]
        with ProcessPoolExecutor(max_workers=4) as workers:
            list(workers.map(job,tasks))
