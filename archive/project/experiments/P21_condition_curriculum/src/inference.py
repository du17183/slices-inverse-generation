"""Frozen CPU evaluation of both independent P21 questions."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from model import MatterGPT,MatterGPTConfig

from common import DESIGN,KEYS,ROOT,SYSTEMS,WINDOW,baseline,endpoint_roles,load,model_path,records,sha,vocab,write

DATA=None
ROLES=None
STOI=None


def initialize():
    global DATA,ROLES,STOI
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    torch.set_num_threads(DESIGN["cpu"]["threads"])
    DATA=records()
    ROLES=endpoint_roles()
    STOI=vocab()
    assert len(STOI)==183


def fetch_model(task,seed):
    folder=model_path(task,seed)
    original=baseline(task,seed)
    cfg=load(original/"config.yaml")["params"]
    assert load(original/"vocab.json")["stoi"]==STOI
    assert cfg["block_size"]==WINDOW
    ch=folder/"model.pt"
    fingerprint=sha(ch)
    assert fingerprint==load(folder/"training.json")["weight_sha"]
    net=MatterGPT(MatterGPTConfig(**cfg))
    assert not net.uses_flash_attn
    net.load_state_dict(torch.load(ch,map_location="cpu",weights_only=True),strict=True)
    net.eval()
    net.requires_grad_(False)
    return net,dict(model=str(ch.relative_to(ROOT)),sha256=fingerprint,
        source_config=str((original/"config.yaml").relative_to(ROOT)),source_config_sha256=sha(original/"config.yaml"),
        properties=cfg["num_props"],checkpoint_type="P17 M1")


def support(task):
    x=np.array([r[task] for r in DATA.values() if r["split"]=="train"])
    positive=x[x>0] if task=="bandgap" else x
    pct=DESIGN["condition"]["tail_quantile"]
    a,b=np.quantile(positive,[pct,1-pct])
    return x,float(a),float(b)


def conditions(task,y,reference,a,b):
    p=DESIGN["condition"]
    def allowed(v):
        if task=="bandgap" and v==0:
            return int((reference==0).sum())>=p["minimum_support"]
        return a<=v<=b and int((np.abs(reference-v)<=p["support_radius"]).sum())>=p["minimum_support"]

    result=[dict(name="true",value=y,supported=allowed(y))]
    for key,step in (("near",p["near"]),("medium",p["medium"]),("far",None)):
        for name,sign in (("low",-1),("high",1)):
            v=y+sign*step if step is not None else (a if sign<0 else b)
            if step is None and sign*(v-y)<p["far_minimum"]:
                continue
            if allowed(v) and all(abs(item["value"]-v)>1.e-10 for item in result):
                result.append(dict(name=key+"_"+name,value=v,supported=True))
    return result


def batch(rows):
    ids=[[STOI[">"],*(STOI[t] for t in r["words"]),STOI["<"]] for r in rows]
    width=max(len(x)-1 for x in ids)
    assert width<=WINDOW
    padded=torch.tensor([x+[STOI["<"]]*(width+1-len(x)) for x in ids],dtype=torch.int64)
    sym=torch.eye(7)[[SYSTEMS.index(r["system"]) for r in rows]]
    return padded[:,:-1],padded[:,1:].contiguous(),sym


def compare_token_distribution(logits,logs):
    center=logits-logits[0]
    center=center-center.mean(-1,keepdim=True)
    rms=center.square().mean(dim=(1,2)).sqrt()
    p=logs.exp()
    tv=.5*(p-p[0]).abs().sum(-1).mean(1)
    mid=torch.logaddexp(logs,logs[0])-math.log(2)
    js=.5*((p*(logs-mid)).sum(-1)+(p[0]*(logs[0]-mid)).sum(-1)).mean(1)
    change=(p.argmax(-1)!=p[0].argmax(-1)).float().mean(-1)
    return rms,tv,js.clamp_min(0),change


@torch.inference_mode()
def condition_trial(net,task):
    train,a,b=support(task)
    selected=sorted((r for r in DATA.values() if r["split"]=="val"),key=lambda r:len(r["words"]))
    output=[]
    step=3
    for offset in range(0,len(selected),step):
        examples=selected[offset:offset+step]
        variants=[conditions(task,r[task],train,a,b) for r in examples]
        rows=[r for r,alternates in zip(examples,variants,strict=True) for _ in alternates]
        prop=torch.tensor([[c["value"]] for alternate in variants for c in alternate],dtype=torch.float32)
        x,y,sym=batch(rows)
        logits=net(x,prop=prop,sym=sym)[0]
        assert torch.isfinite(logits).all()
        log_probs=F.log_softmax(logits,dim=-1)
        nll=-log_probs.gather(-1,y.unsqueeze(-1)).squeeze(-1)
        consumed=0
        for r,alternates in zip(examples,variants,strict=True):
            n=len(r["words"])
            stop=consumed+len(alternates)
            lp=log_probs[consumed:stop,:n+1]
            size=(logits[consumed:stop,:n+1])
            loss=nll[consumed:stop,:n+1]
            rms,tv,js,change=compare_token_distribution(size,lp)
            for i,c in enumerate(alternates):
                c.update(nll=float(loss[i].mean()),body_nll=float(loss[i,:n].mean()),
                    eos_nll=float(loss[i,n]),eos_probability=float(lp[i,n,STOI["<"]].exp()),
                    centered_logit_rms=float(rms[i]),tv=float(tv[i]),js=float(js[i]),argmax_shift=float(change[i]),
                    label_abs_error=abs(c["value"]-r[task]))
            output.append(dict(group=r["group"],length=n,system=r["system"],label=r[task],conditions=alternates))
            consumed=stop
        assert consumed==len(rows)
    return output,dict(low=a,high=b,val=len(selected),train=len(train))


@torch.inference_mode()
def teacher_trial(net):
    selected=sorted(DATA.values(),key=lambda r:len(r["words"]))
    result=[]
    step=DESIGN["cpu"]["max_batch"]
    for offset in range(0,len(selected),step):
        rows=selected[offset:offset+step]
        x,y,sym=batch(rows)
        prop=torch.tensor([[r["eform"],r["bandgap"]] for r in rows],dtype=torch.float32)
        z=net(x,prop=prop,sym=sym)[0]
        assert torch.isfinite(z).all()
        nll=-F.log_softmax(z,dim=-1).gather(-1,y.unsqueeze(-1)).squeeze(-1)
        pred=z.argmax(-1)
        for i,r in enumerate(rows):
            n=len(r["words"])
            idx=ROLES[r["group"]]
            assert all(int(y[i,t])==gold for t,(role,gold) in idx.items())
            wrong=(pred[i,:n+1]!=y[i,:n+1]).float()
            u=[t for t,(role,_) in idx.items() if role==1]
            v=[t for t,(role,_) in idx.items() if role==2]
            result.append(dict(group=r["group"],split=r["split"],length=n,
                nll=float(nll[i,:n+1].mean()),body_nll=float(nll[i,:n].mean()),
                endpoint_error=float(wrong[u+v].mean()),endpoint_u_error=float(wrong[u].mean()),
                endpoint_v_error=float(wrong[v].mean()),tok_error=float(wrong.mean()),
                eos_error=float(wrong[n]),eos_nll=float(nll[i,n]),
                premature_eos_argmax=float((pred[i,:n]==STOI["<"]).float().mean())))
    return result,dict(train=1903,val=238)


def job(item):
    task,seed=item
    start=time.monotonic()
    net,identity=fetch_model(task,seed)
    output,scope=teacher_trial(net) if task=="joint" else condition_trial(net,task)
    assert not torch.cuda.is_initialized()
    name=f"data/frozen_{task}_{seed}.json"
    write(name,dict(task=task,train_seed=seed,identity=identity,scope=scope,groups=output,
                    seconds=time.monotonic()-start))
    return name,len(output),time.monotonic()-start


def main():
    schedule=[(t,s) for t in ("eform","bandgap","joint") for s in DESIGN["seeds"]]
    with ProcessPoolExecutor(max_workers=DESIGN["cpu"]["workers"],initializer=initialize) as pool:
        jobs=[pool.submit(job,x) for x in schedule]
        for future in as_completed(jobs):
            print(future.result(),flush=True)
    print("PASS: all nine frozen M1 jobs",flush=True)


if __name__=="__main__":
    main()
