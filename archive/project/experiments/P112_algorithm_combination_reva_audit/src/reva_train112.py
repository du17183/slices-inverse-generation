"""Four equal-budget REVA arms with stateless view choice and raw test readout."""
import os,random,socket,sys,time
import numpy as np
import torch
import torch.nn.functional as F
from core112 import *
from arch46 import Replica
from data45 import BOS,EOS,SYSTEMS
import train79

ARM_VIEWS=("A0","A1","A2","A3")
STEPS=(0,625,1250)

def chooser(arm,seed,group,epoch,canon,options):
    if arm not in ARM_VIEWS:raise ValueError(arm)
    if arm=="A0" or len(options)<=1:return canon
    kth=lambda *x:int(key112("views",seed,group,*x)[:16],16)
    if arm=="A1":
        return options[random.Random(kth("fixed")).randrange(len(options))]
    if arm=="A2":
        return options[random.Random(kth("dynamic",epoch)).randrange(len(options))]
    j=epoch%len(options);cycle=epoch//len(options)
    order=list(range(len(options)))
    random.Random(kth("balanced",cycle)).shuffle(order)
    return options[order[j]]

def token_h(a):return text_sha(bytes(a).hex())

def schedule_rows(arm,seed,order,data,opts):
    for k,indices in enumerate(order):
        batch=[];v=[]
        for i in indices:
            r=data[int(i)];g=r["group"]
            vv=chooser(arm,seed,g,k//625,r["ids"],opts.get(g,[r["ids"]]))
            assert vv[0]==BOS and vv[-1]==EOS and len(vv)==len(r["ids"])
            assert len(r["roles"])==len(vv)-1
            batch.append(r|{"ids":vv});v.append((g,token_h(vv),vv!=r["ids"]))
        yield batch,v

def rng(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed(seed)

def checkpoint(path,blob):
    q=path.with_suffix(".partial")
    torch.save(blob,q);q.replace(path)

def validate_panel(model,panel,views,save_to=None):
    previous=model.training; model.eval()
    rows_=[];arrays=[]
    with torch.inference_mode():
        for view in views:
            stored=[]
            for i in range(0,len(panel),16):
                q=panel[i:i+16];ys=[r[view] for r in q]
                seq=[y[:-1] for y in ys]; lengths=[len(x) for x in seq]
                w=max(lengths)
                x=torch.tensor([s+[EOS]*(w-l) for s,l in zip(seq,lengths,strict=True)],device="cuda")
                y=torch.tensor([s[1:]+[-100]*(w-l) for s,l in zip(ys,lengths,strict=True)],device="cuda")
                p=torch.tensor([[r["energy"]] for r in q],device="cuda",dtype=torch.float32)
                s=torch.eye(7,device="cuda")[[SYSTEMS.index(r["system"]) for r in q]]
                z=model.base(x,prop=p,sym=s)[0]
                assert torch.isfinite(z).all()
                rr=F.cross_entropy(z.float().transpose(1,2),y,ignore_index=-100,reduction="none").sum(1).tolist()
                for r,ll,loss in zip(q,lengths,rr,strict=True):
                    rows_.append(dict(group=r["group"],tag=view,tokens=ll,nll=loss/ll,sum_nll=loss,view_sha=token_h(r[view])))
                if save_to is not None:
                    stored.extend(z[torch.arange(len(x),device=z.device),torch.tensor(lengths,device=z.device)-1].cpu().numpy())
            if save_to is not None:arrays.append(np.stack(stored))
    model.train(previous)
    if save_to is not None:
        np.savez_compressed(save_to,logits=np.stack(arrays),view=np.array(views),group=np.array([r["group"] for r in panel]))
    return rows_

def main(seed,stage):
    check_pre()
    assert socket.gethostname().split(".")[0]=="compute-2" and os.environ["CUDA_VISIBLE_DEVICES"]==os.environ["P112_UUID"]
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(9,0)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    q=read(M/"reva_lock.json");assert q["status"]=="PASS"
    checked(M/"reva_free_generation_scope.md",q["scope_sha"])
    checked(q["dataset"],q["dataset_sha"]);checked(q["weights"]["path"],q["weights"]["sha"])
    opts=P104/"data/P104_training_views_token_ids.json";checked(opts,q["train_views_sha"])
    tf=M/f"reva_tape_{seed}.npy";checked(tf,q["tapes"][str(seed)])
    rn=read(q["dataset"]);opts=read(opts);tape=np.load(tf,allow_pickle=False)
    for k,ha in q["panels"].items():checked(D/f"reva_{k}.json",ha)
    val=read(D/"reva_val.json");test=read(D/"reva_test.json");seen=read(D/"reva_seen_unseen.json")
    root=D/"models"/str(seed);root.mkdir(parents=True)
    pilot=stage=="pilot"
    if not pilot:
        assert read(M/"H3_pilot_gate.json")["status"]=="PASS"
    # Put real alternatives in the same pilot tape for all arms. Do not touch formal tapes.
    if pilot:
        augmented=[i for i,r in enumerate(rn) if r["group"] in opts]
        remaining=[i for i,r in enumerate(rn) if r["group"] not in opts]
        tape=np.array(augmented[:16]+remaining[:16]+augmented[16:64]+remaining[16:64]).reshape(4,32)
        np.save(root/"pilot_tape.npy",tape)
        val=val[:12]
    totals=[]
    for arm in ARM_VIEWS:
        d=root/arm;d.mkdir()
        origin=time.monotonic()
        rng(seed)
        model=Replica("M1",42).train().cuda()
        init=model.base.head.weight.detach().cpu().contiguous().numpy().tobytes()
        init_h=__import__("hashlib").sha256(init).hexdigest()
        optimizer=train79.opt_for(model)
        rng(seed)
        train=dict(tokens=0,views=0,event_s=0.,elapsed_s=0.)
        val_points=[]
        torch.cuda.reset_peak_memory_stats()
        def snapshot(i):
            rr=validate_panel(model,val,("A0",))
            v=sum(r["sum_nll"] for r in rr)/sum(r["tokens"] for r in rr)
            val_points.append(dict(step=i,canonical_nll=v))
            checkpoint(d/f"step_{i}.pt",dict(step=i,seed=seed,arm=arm,model=model.state_dict(),source=q["weights"]["sha"],
                                               dataset_sha=q["dataset_sha"],tape_sha=q["tapes"][str(seed)]))
            save(d/f"validation_{i}.json",rr)
            print(seed,arm,"validation",i,v,flush=True)
        snapshot(0)
        with (d/"updates.jsonl").open("x",buffering=1) as log, (d/"selected_views.jsonl").open("x",buffering=1) as ledger:
            for i,(batch,views) in enumerate(schedule_rows(arm,seed,tape,rn,opts),1):
                rec=train79.update(model,optimizer,batch)
                train["tokens"]+=rec["tokens"]
                assert rec["tokens"]==sum(len(r["ids"])-1 for r in batch) and rec["auxiliary_tokens"]==0
                assert rec["gradient_norm"]>0
                changes=sum(v[2] for v in views)
                train["views"]+=changes
                train["event_s"]+=rec["gpu_event_s"]
                train["elapsed_s"]+=rec["step_wall_s"]
                log.write(json.dumps(rec|dict(step=i,alternate_rows=changes),allow_nan=False)+"\n")
                ledger.write(json.dumps(dict(step=i,views=views))+"\n")
                if i in STEPS or (pilot and i==4):snapshot(i)
                if i%125==0:print(seed,arm,i,train["event_s"],flush=True)
        if not pilot:assert train["tokens"]==5752002 and i==1250
        elif arm in ("A2","A3"):assert train["views"]>0
        best=min(val_points,key=lambda r:(r["canonical_nll"],r["step"]))
        pp=d/f"step_{best['step']}.pt"; sha_ckpt=sha(pp)
        if not pilot:
            ready=torch.load(pp,map_location="cpu",weights_only=True);model.load_state_dict(ready["model"],strict=True)
            for nm,panel in (("heldout_structure",test),("seen_unseen",seen)):
                records=validate_panel(model,panel,("A0","A1"),d/f"{nm}.npz")
                save(d/(nm+".json"),records)
        out=dict(arm=arm,seed=seed,steps=i,source_sha=q["weights"]["sha"],init_head_sha=init_h,best=best,ckpt=str(pp),
                checkpoint_sha=sha_ckpt,validation=val_points,wall_s=time.monotonic()-origin,training=train,
                memory_allocated=torch.cuda.max_memory_allocated(),optimizer=dict(train79.OPTIONS))
        save(d/"done.json",out);totals.append(out)
        print(seed,arm,"DONE",train,flush=True)
        del model,optimizer
    assert len({r["training"]["tokens"] for r in totals})==len({r["init_head_sha"] for r in totals})==1
    report=dict(status="PASS",stage=stage,seed=seed,arms=totals)
    save(root/"receipt.json",report)
    if pilot:save(M/"H3_pilot_gate.json",report)

if __name__=="__main__":main(int(sys.argv[1]),sys.argv[2])
