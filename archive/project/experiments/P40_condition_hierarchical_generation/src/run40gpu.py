"""Frozen teacher-forced layer probes and paired C0/C2 conditional rollouts."""
import argparse
from collections import Counter
import time

import numpy as np
import torch

from core40 import (BOS,DATA,EOS,HERE,MODES,N,RUN,STOI,VALUES,VOCAB,WINDOW,SYMS,condition_input,digest,
                    dump,net_weights,prepare_vocab,probabilities,read,seed_for,token_events)
from cache33 import BlockCache
from gpu30 import GPU
from mask30 import Masks,Prefix
from readout28 import decode_completion


def archive_probe(m,g,kind,plan,gpu):
    dest=RUN/"probes"/kind
    dest.mkdir(parents=True,exist_ok=False)
    # Each physical forward batch contains one row from each frozen energy rank stratum.
    ranked=np.asarray(plan["validation"],dtype=object).reshape(8,8)
    cohort=ranked.T.flatten().tolist()
    y=np.array([float(x["Energy"]) for x in cohort])
    # Permute conditions within each network batch, unrelated to order of energy bins.
    cyclic=np.empty(len(cohort),int)
    for offset in range(0,len(cohort),8):
        idx=offset+np.random.default_rng(seed_for("teacher-condition-derangement",offset)).permutation(8)
        cyclic[idx]=np.roll(idx,-1)
    mean=plan["raw_mean"] if kind=="raw" else plan["standardized_stats"]["mean"]
    controls=dict(truth=y,train_mean=np.full(len(y),mean),shuffled=y[cyclic],zero_input=None)
    controls.update({k:np.full(len(y),v) for k,v in VALUES.items()})
    cases=list(controls)
    print("Frozen probe",kind,cases,flush=True)
    tmp=[]
    started=time.monotonic()
    for lo in range(0,len(y),8):
        gpu.validate()
        b=cohort[lo:lo+8]
        ids=[[STOI[w] for w in row["SLICES"].split()]+[EOS] for row in b]
        n=max(map(len,ids))
        x=torch.tensor([[BOS]+rr[:-1]+[EOS]*(n-len(rr)) for rr in ids],device="cuda")
        sy=torch.eye(7,device="cuda")[[SYMS.index(r["Crystal_System"]) for r in b]]
        k=12
        sites=[]
        roles=[]
        names=("BOS","quarter","middle","threequarters","last","Node","U","V","periodic","EOS","Header","Other")
        for ii,rr in enumerate(ids):
            rs,_=token_events([VOCAB[v] for v in rr],g)
            roles.append(rs)
            points=[0,*[int(round(v*(len(rr)-1))) for v in (.25,.5,.75,1.)]]
            for name in names[5:]:
                candidates=[i for i,a in enumerate(rs) if a==name]
                points.append(candidates[len(candidates)//2] if candidates else -1)
            assert len(points)==k
            sites.append(points)
        pos=torch.tensor(sites,device="cuda")
        loc=torch.cat((torch.zeros((len(b),1),dtype=torch.long,device="cuda"),(pos+1).clamp_min(0)),1)
        batch=torch.arange(len(b),device="cuda")[:,None]
        hstore={}
        labels=[f"{stream}{i}" for stream in ("prop","sym") for i in range(9)]+["fusion","head_input"]

        def save(name,z):
            hstore[name]=z[batch,loc].float().cpu().numpy()

        handles=[]
        for label,stream in (("prop",m.blocks_1),("sym",m.blocks_2)):
            def before(layer,inputs,label=label):
                save(label+"0",inputs[0])
            handles.append(stream[0].register_forward_pre_hook(before))
            for i,layer in enumerate(stream,1):
                def after(mod,inputs,out,name=f"{label}{i}"):
                    save(name,out[0])
                handles.append(layer.register_forward_hook(after))
        for name,layer in (("fusion",m.linear),("head_input",m.ln_f)):
            def hook(module,inputs,out,name=name):
                save(name,out)
            handles.append(layer.register_forward_hook(hook))
        hold=[]; hidden=[]; used=[]
        try:
            for name,v in controls.items():
                physical=v[lo:lo+len(b)] if v is not None else np.zeros(len(b))
                inp=condition_input(kind,physical,plan["standardized_stats"]) if v is not None else physical
                inp=torch.tensor(inp,dtype=torch.float32,device="cuda")[:,None]
                z=m(x,prop=inp,sym=sy)[0].float().cpu().numpy()
                assert len(hstore)==len(labels)
                hold.append(z)
                hidden.append(np.stack([hstore[q] for q in labels],axis=1))
                used.append(inp[:,0].cpu().tolist())
        finally:
            for h in handles:
                h.remove()
        stack=np.stack(hidden)
        assert np.array_equal(stack[0,:,9:18],stack[1,:,9:18])
        path=dest/f"batch_{lo//8:02d}.npz"
        np.savez_compressed(path,logits=np.stack(hold),hidden=stack,target_ids=np.array([s+[EOS]*(n-len(s)) for s in ids]),
                       anchors=np.array(sites),lengths=np.array(list(map(len,ids))),property_input=np.array(used),
                       variants=np.array(cases),layers=np.array(labels),events=np.array(names))
        tmp.append(dict(n=len(b),rows=[dict(group=r["Group_ID"],energy=float(r["Energy"]),system=r["Crystal_System"],
             roles=roles[ii],seq_len=len(ids[ii]),shuffled_group=cohort[cyclic[lo+ii]]["Group_ID"],
             shuffled_energy=float(y[cyclic[lo+ii]])) for ii,r in enumerate(b)] ,
             path=str(path.relative_to(HERE)),sha256=digest(path)))
    return dict(kind=kind,batches=tmp,held_local_s=time.monotonic()-started,forward_calls=len(tmp)*len(cases))


@torch.inference_mode()
def simulate(m,g,mode,label,goal,req,gpu):
    def tick():
        return time.monotonic()
    before=tick()
    p=torch.full((len(req),1),float(goal),dtype=torch.float32,device="cuda")
    s=torch.eye(7,device="cuda")[[SYMS.index(r["target_system"]) for r in req]]
    kv=BlockCache(m,p,s)
    masks=Masks(g)
    states=[Prefix(g) for _ in req]
    words=[[] for _ in req]
    done=[False for _ in req]
    dead=[None for _ in req]
    uniform=np.asarray([np.random.default_rng(r["seed"]).random(WINDOW) for r in req])
    parser=0.0
    for t in range(WINDOW):
        if t%32==0:
            gpu.validate()
        if all(done):
            break
        start=tick()
        access=np.ones((len(req),N),dtype=bool)
        if mode=="C2":
            access.fill(False)
            for i,state in enumerate(states):
                if done[i]:
                    access[i,EOS]=True
                    continue
                ids=masks.allowed_ids(state,WINDOW-t)
                if ids:
                    access[i,list(ids)]=True
                else:
                    done[i]=True
                    dead[i]=t
                    access[i,EOS]=True
        if all(done):
            break
        feed=[[] if b else ([r[-1]] if r else [BOS]) for b,r in zip(done,words,strict=True)]
        parser+=tick()-start
        z=kv.verify(feed)[:,0]
        guided=torch.from_numpy(access).to(z.device) if mode=="C2" else None
        p=probabilities(z,guided).cpu().numpy()
        kv.settle(list(map(len,feed)))
        start=tick()
        cdf=np.cumsum(p,dtype=np.float64,axis=-1)
        threshold=uniform[:,t]*cdf[:,-1]
        for i,v in enumerate(words):
            if done[i]:
                continue
            k=int(np.searchsorted(cdf[i],threshold[i],side="right"))
            assert p[i,k]>0 and access[i,k]
            v.append(k)
            done[i]=k==EOS
            if mode=="C2":
                states[i].append(VOCAB[k])
        parser+=tick()-start
    torch.cuda.synchronize()
    cycles=kv.requests+kv.init_calls
    rows=[]
    for r,v,f,state in zip(req,words,dead,states,strict=True):
        extended=v+[EOS]*(WINDOW-len(v)) if v and v[-1]==EOS else v
        body,end,status=decode_completion(extended)
        if f is not None:
            status="CONSTRAINT_DEAD_END"
        if mode=="C2" and v and v[-1]==EOS:
            assert state.phase=="ended"
        cid=r["index"]
        reconst=seed_for("structure",cid)%(2**32-1)
        rows.append(dict(sample_id=f"{mode}:{label}:{cid:03d}",**r,candidate_id=cid,rng_seed=reconst-cid,
            mode=mode,target_label=label,condition={"formation_energy_per_atom":goal},arm=mode,
            token_ids=extended,first_eos=end,readout_status=status,slices=body or "",decode_this=True,dead_step=f,
            generated_positions=len(v),training_seed=42,checkpoint="P14/P30 eform seed42"))
    return rows,dict(modes=mode,variant=label,physical_forwards=cycles,parser_seconds=parser,
              effective_tokens=sum(map(len,words)),calculated_tokens=kv.row_tokens+len(req),seconds=tick()-before)


@torch.inference_mode()
def main(uuid):
    h=GPU(uuid,HERE/"logs/gpu_telemetry.csv")
    p=read(DATA/"input_design.json")
    req=read(DATA/"request_design.json")
    g=prepare_vocab()
    start=time.monotonic()
    archive=[]
    try:
        for id in ("standardized","raw"):
            model=net_weights(id,"cuda:0")
            archive.append(archive_probe(model,g,id,p,h))
            if id=="standardized":
                del model
        dump(DATA/"teacher_probe_receipt.json",archive)
        conditions=dict(**VALUES,mean=p["raw_mean"],zero=0.)
        progress=[]
        for mode in MODES:
            for label,goal in conditions.items():
                steps=[]
                results=[]
                for i in range(0,len(req),16):
                    group=req[i:i+16]
                    res,meta=simulate(model,g,mode,label,goal,group,h)
                    results.extend(res)
                    steps.append(meta)
                assert len(results)==128
                raw=RUN/"generation"/mode/label/"raw.json"
                dump(raw,results)
                progress.append(dict(mode=mode,condition=goal,label=label,batches=steps,requests=len(results),
                                     path=str(raw.relative_to(HERE)),sha256=digest(raw)))
                dump(DATA/"generation_progress.json",progress)
                print("P40 gen",mode,label,len(results),sum(v["physical_forwards"] for v in steps),flush=True)
        dump(DATA/"generation_gpu_receipt.json",dict(arms=progress,seconds=time.monotonic()-start,uuid=uuid,
             training_seed=42,training=False,peak_bytes=torch.cuda.max_memory_allocated()))
    finally:
        h.finish()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("uuid")
    main(p.parse_args().uuid)
