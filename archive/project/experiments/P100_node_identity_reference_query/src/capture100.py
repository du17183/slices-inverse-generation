"""Teacher-forced capture only; no optimizer or sampling in this process."""
import importlib
import os
import socket
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common100 import *
from combination import build
from constraints import Grammar
from data45 import START_SHA, STOI, batch
from mask30 import Masks, Prefix

ID = [STOI[str(i)] for i in range(20)]
IDS = torch.as_tensor(ID)
TOL = CFG["lse_tolerance"]
AT, RT = TOL["atol"], TOL["rtol"]


def prepare(data):
    grammar=Grammar(STOI)
    filter_=Masks(grammar)
    one=[]
    for item in data:
        state=Prefix(grammar)
        positions,decl,elements=[],[],[]
        refs=defaultdict(int)
        for t,gold in enumerate(item["ids"][1:]):
            role=item["roles"][t]
            allowed=filter_.allowed_ids(state,415-t)
            assert gold in allowed,(item["group"],t,role,state.phase,gold)
            if role in (2,3):
                inferred=3 if state.phase=="second" else 2 if state.phase in ("atoms","edge") else 0
                assert inferred==role and gold in ID and len(decl)==state.n
                j=ID.index(gold)
                assert 0<=j<len(decl) and decl[j]<=t
                legal=[k in allowed for k in ID]
                nonendpoint=len(set(allowed)-set(ID))
                same=elements.count(elements[j])>1
                anchor=state.u if inferred==3 else -1
                positions.append(dict(t=t,gold=j,role=inferred,gap=t-decl[j],
                    legal=legal,n=len(decl),declaration=decl[j],same_element=same,repeat=refs[j]>0,
                    anchor=anchor,edges=len(state.keys),nonendpoint=nonendpoint))
                refs[j]+=1
            if role==1:
                decl.append(t+1)
                elements.append(gold)
            state.append(grammar.itos[gold])
        assert positions and state.phase=="ended"
        one.append(dict(positions=positions,decl=decl,elems=elements))
    return one


def execution_contract(c):
    assert socket.gethostname()=="compute-2"
    assert read(M/"split_receipt.json")["status"]=="PASS"
    assert read(M/"vocabulary.json")==STOI
    assert all(sha(HOME/name)==h for h,name in (x.split() for x in (M/"protocol.sha256").read_text().splitlines()))
    assert sha(c["path"])==c["sha256"]


def align(tensor, width):
    assert tensor.shape[1] in (width,width+1)
    return tensor[:, -width:]


def fp32_setup():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision("highest")


def select(c, splits, device):
    path = c["path"]
    execution_contract(c)
    started=time.monotonic()
    weights=torch.load(path,map_location="cpu",weights_only=True)
    assert (weights["arm"],weights["seed"],weights["step"],weights["source_sha256"])==(c["arm"],c["seed"],c["step"],START_SHA)
    wrapper=build(c["arm"],c["seed"])
    wrapper.load_state_dict(weights["model"],strict=True)
    del weights
    is_ptr=c["arm"].startswith("PRA")
    assert wrapper.k==(2 if c["arm"] in ("K2","PRA-K2") else 1)
    model=wrapper.base.eval().requires_grad_(False).to(device)
    del wrapper
    assert bool(getattr(model,"enabled",False))==is_ptr
    assert (model.config.n_embd,model.block_size,model.head.out_features)==(512,415,183)
    assert isinstance(model.head,torch.nn.Linear) and model.head.weight.dtype==torch.float32
    torch.cuda.reset_peak_memory_stats(device)
    state={}
    def hook(k):
        def collect(_m,_a,r):
            state[k]=r
        return collect
    hooks=[model.head.register_forward_hook(hook("vocab")),model.ln_f.register_forward_hook(hook("H"))]
    if is_ptr:
        for name in ("key","query","gate"):
            hooks.append(getattr(model.structure,name).register_forward_hook(hook(name)))
    cases=[]
    idd=IDS.to(device)
    for split in splits:
        cfile=D/f"{c['seed']}_{c['arm']}_{split}.npz"
        side=cfile.with_suffix(".json")
        if side.exists():
            assert read(side)["output_sha256"]==sha(cfile)
            cases.append(read(side))
            continue
        if not is_ptr and split=="train":
            raise ValueError("Only PRA-MLE captures training data.")
        rr=read(M/f"{split}_rows.json")
        pp=prepare(rr)
        seq_start=time.monotonic()
        chunks=defaultdict(list)
        d_hidden=[]
        d_elem=[]
        d_pos=[]
        maxerr=defaultdict(float)
        forwards=0
        gpu_s=0.0
        for i in range(0,len(rr),12):
            mini=rr[i:i+12]
            x,y,_,prop,sym,_=batch(mini)
            assert torch.equal(prop[:,0],torch.tensor([r["energy"] for r in mini],dtype=torch.float32))
            x,prop,sym=[o.to(device) for o in (x,prop,sym)]
            torch.cuda.synchronize()
            t0=time.monotonic()
            z=model(x,prop=prop,sym=sym)[0]
            forwards+=1
            h=align(state["H"],x.shape[1])
            base=align(state["vocab"],x.shape[1])
            assert bool(torch.isfinite(z).all() and torch.isfinite(base).all() and torch.isfinite(h).all())
            info=[(j,q) for j,struct in enumerate(pp[i:i+12]) for q in struct["positions"]]
            pos=torch.tensor([q["t"] for _,q in info],device=device)
            ix=torch.tensor([j for j,_ in info],device=device)
            dslot=torch.tensor([q["legal"] for _,q in info],device=device,dtype=torch.bool)
            vb=base[ix,pos].float()
            fu=z[ix,pos].float()
            vleg=vb.index_select(-1,idd)
            fleg=fu.index_select(-1,idd)
            full_lse=vb.logsumexp(1)
            A_lse=vleg.masked_fill(~dslot,-torch.inf).logsumexp(1)
            qv=(vleg.masked_fill(~dslot,-torch.inf)-A_lse[:,None]).exp()
            sample=torch.linspace(0,len(info)-1,min(len(info),17),device=device).long()
            direct=model.head(h[ix[sample],pos[sample]])
            chunked=torch.cat([F.linear(h[ix[sample],pos[sample]],model.head.weight[k:k+37],
                           None if model.head.bias is None else model.head.bias[k:k+37])
                           for k in range(0,183,37)],dim=1)
            dense_softmax=direct.masked_fill(~torch.zeros_like(direct,dtype=torch.bool).scatter_(1,idd.expand(len(sample),-1),dslot[sample]),-torch.inf).softmax(1)
            lm=direct.index_select(1,idd).masked_fill(~dslot[sample],-torch.inf).logsumexp(1)
            pairs=dict(native=(vb[sample],direct),chunked=(chunked,direct),
                       full_lse=(full_lse[sample],direct.logsumexp(1)),end_lse=(A_lse[sample],lm),
                       mass=((A_lse-full_lse).exp()[sample],(lm-direct.logsumexp(1)).exp()),
                       conditional=(qv[sample],dense_softmax.index_select(1,idd)))
            for k,(a,b) in pairs.items():
                torch.testing.assert_close(a,b,atol=AT,rtol=RT)
                maxerr[k]=max(maxerr[k],float((a-b).abs().max()))
            # Preserve the native fusion end distribution and raw slot scores independently.
            if is_ptr:
                keys=state["key"][ix]
                query=state["query"][ix,pos]
                scores=(keys*query[:,None,:]).sum(-1)/np.sqrt(96.)
                visible=torch.arange(20,device=device)[None,:]<torch.as_tensor([q["n"] for _,q in info],device=device)[:,None]
                assert not bool((dslot&~visible).any())
                ptr=scores.masked_fill(~visible,-torch.inf).softmax(1)
                gate=state["gate"][ix,pos,0].float()
                reconstructed=(1-gate.sigmoid()[:,None])*vb.softmax(1)
                reconstructed[:,idd]+=gate.sigmoid()[:,None]*ptr
                torch.testing.assert_close(reconstructed,fu.softmax(1),atol=2e-6,rtol=3e-5)
                maxerr["fusion"]=max(maxerr["fusion"],float((reconstructed-fu.softmax(1)).abs().max()))
                for k,value in dict(pointer_scores=scores,pointer_full=ptr,visible=visible,gate=gate,
                                    query_h=h[ix,pos]).items():
                    chunks[k].append(value.detach().cpu().numpy())
                decl_pos=torch.as_tensor([q["decl"]+[-1]*(20-len(q["decl"])) for q in pp[i:i+12]],device=device)
                Dslots=h.gather(1,decl_pos.clamp_min(0)[:,:,None].expand(-1,-1,512)).masked_fill(decl_pos[:,:,None]<0,0)
                d_hidden.append(Dslots.detach().cpu().numpy())
                d_elem.extend(q["elems"]+[-1]*(20-len(q["elems"])) for q in pp[i:i+12])
                d_pos.extend(q["decl"]+[-1]*(20-len(q["decl"])) for q in pp[i:i+12])
            if i==0:
                # Same prefix and two future continuations, selected endpoints before the cut only.
                t=int(info[0][1]["t"])
                cut=t+1
                full=z[0,t].clone()
                state_original=h[0,t].clone()
                if cut<x.shape[1]:
                    altered=x[:1].clone()
                    altered[0,cut:]=STOI["<"]
                    z_alt=model(altered,prop=prop[:1],sym=sym[:1])[0][0,t]
                    forwards+=1
                    z_cut=model(x[:1,:cut],prop=prop[:1],sym=sym[:1])[0][0,t]
                    forwards+=1
                    for label,xx in (("future_tokens",z_alt),("truncation",z_cut)):
                        torch.testing.assert_close(full,xx,**CFG["causal_tolerance"])
                        maxerr[label]=float((full-xx).abs().max())
                    torch.testing.assert_close(state_original,align(state["H"],cut)[0,t],**CFG["causal_tolerance"])
            torch.cuda.synchronize()
            gpu_s+=time.monotonic()-t0
            for k,value in dict(raw_legal_logits=vleg, fused_legal_logits=fleg, full_lse=full_lse, end_lse=A_lse,
                                fused_full_lse=fu.logsumexp(1), legal=dslot,group_index=ix+i).items():
                chunks[k].append(value.detach().cpu().numpy())
            for k in ("t","gold","role","gap","n","declaration","same_element","repeat","anchor","edges","nonendpoint"):
                chunks[k].append(np.asarray([q[k] for _,q in info]))
        out={k:np.concatenate(v) for k,v in chunks.items()}
        if is_ptr:
            out.update(node_h=np.concatenate(d_hidden),node_elem=np.asarray(d_elem,dtype=np.int16),
                       node_pos=np.asarray(d_pos,dtype=np.int16))
        out["group_ids"]=np.asarray([r["group"] for r in rr])
        assert len(out["gold"])==sum(len(p["positions"]) for p in pp)
        assert len(set(zip(out["group_index"].tolist(),out["t"].tolist())))==len(out["gold"])
        tmp=cfile.with_suffix(".partial.npz")
        np.savez(tmp,**out)
        tmp.replace(cfile)
        d=dict(seed=c["seed"],arm=c["arm"],split=split,structures=len(rr),endpoints=len(out["gold"]),
               forwards=forwards,loop_s=gpu_s,wall_s=time.monotonic()-seq_start,precision="FP32",
               native_generation_temperature=.9,analysis_temperature=1.,checkpoint_sha256=c["sha256"],
               token_sha=sha(M/"vocabulary.json"),output=str(cfile.relative_to(HOME)),bytes=cfile.stat().st_size,
               output_sha256=sha(cfile),maxerr=dict(maxerr),parameter_count=sum(p.numel() for p in model.parameters()),
               output_head_bias=model.head.bias is not None,tied_embedding=model.head.weight.data_ptr()==model.tok_emb.weight.data_ptr(),
               model_source=str(Path(importlib.import_module(model.__class__.__module__).__file__).resolve()),
               loaded_config={k:getattr(model.config,k) for k in ("n_embd","n_layer","n_head","vocab_size","block_size")},
               gpu=os.environ["P100_PHYS"],uuid=os.environ["CUDA_VISIBLE_DEVICES"],
               peak_bytes=torch.cuda.max_memory_allocated(device))
        dump(side,d)
        cases.append(d)
        print("CAPTURE",c["seed"],c["arm"],split,len(out["gold"]),round(d["wall_s"],2),d["maxerr"],flush=True)
    for entry in hooks:
        entry.remove()
    del model
    torch.cuda.empty_cache()
    return cases


@torch.inference_mode()
def main():
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument("--card",type=int,required=True)
    args=cli.parse_args()
    fp32_setup()
    assert args.card in (0,6)
    dev=torch.device("cuda:0")
    assert torch.cuda.device_count()==1 and "H20" in torch.cuda.get_device_name(dev)
    cases=read(M/"cases.json")
    items=[]
    for i,c in enumerate(cases):
        if (0,6)[i%2]!=args.card:
            continue
        splits=("train","dev","test") if c["arm"]=="PRA" else ("dev","test")
        items+=select(c,splits,dev)
    dump(M/f"capture_card{args.card}.json",items)


if __name__=="__main__":
    main()
