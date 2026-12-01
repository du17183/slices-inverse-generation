"""Paired prefix distribution and layer diagnosis on saved checkpoints."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import argparse
import csv
import math

import numpy as np
import torch
from torch.nn import functional as F

from common77 import ARMS,OLD,OUT,cases,checkpoint,deadline,dump,read,sha
from constraints import Grammar
from data45 import BOS,EOS,STOI,SYSTEMS
from mask30 import Masks,Prefix
from generate77 import bootstrap_gpu,model_for
from conditionx import probe_eval

COLUMNS=("kl_raw","kl_c2","entropy_raw","entropy_c2","top1","top5_mass","eos_prob","legal_mass","target_prob","nll","index_mass","period_mass")
HORIZON=415
G=Grammar(STOI)


def key(item):
    return sha256(("P77/probe/"+str(item)).encode()).digest()


def pick(rows,k,fn):
    assert len(rows)>=k
    return sorted(rows,key=lambda v:key(fn(v)))[:k]


def generated(folder,n,panel):
    valid=[read(p) for p in sorted(folder.glob("*.json"))]
    valid=[r for r in valid if r["reasonable"] and r["first_eos"] is not None]
    return [dict(id=r["sample_id"],ids=[BOS,*r["token_ids"][:r["first_eos"]+1]],energy=r["condition"]["formation_energy_per_atom"],
                 system=r["target_system"],panel=panel) for r in pick(valid,n,lambda q:q["sample_id"])]


def prepare():
    from data45 import get
    out=[]
    for split,panel in (("A_train","train"),("A_val","validation")):
        out += [dict(id=r["group"],ids=r["ids"],energy=r["energy"],system=r["system"],panel=panel)
                for r in pick(get(split),32,lambda q:q["group"])]
    independent=read(OLD/"mechanism/independent_encoding.json")
    support=[r for r in independent if r["status"]=="OK"]
    out += [dict(id=r["material"],ids=r["ids"],energy=r["energy"],system=r["system"],panel="external_wbm")
            for r in pick(support,32,lambda q:q["material"])]
    old=OLD/"reconstruction/results/A0"
    out += generated(old,32,"frozen_output")
    for case in cases(250):
        out += generated(OUT/"reconstruction/results"/case,8,"tuned_output")
    assert len(out)==len({r["id"] for r in out})==160
    for r in out:
        assert r["ids"][0]==BOS and r["ids"][-1]==EOS and 3<=len(r["ids"])<=416
    dump(OUT/"manifests/prefix_probes.json",out)
    print("LOCKED PROBES",Counter(r["panel"] for r in out),sha(OUT/"manifests/prefix_probes.json"),flush=True)


def tape(rows):
    n=len(rows)
    length=max(min(len(r["ids"]),HORIZON) for r in rows)
    x=np.full((n,length),EOS,dtype=np.int64)
    labels=np.full((n,length),-100,dtype=np.int64)
    allowed=np.zeros((n,length,len(STOI)),dtype=bool)
    legal_n=np.full((n,length),-1,dtype=np.int16)
    role=np.full((n,length),-1,dtype=np.int8)
    sampled=[]
    axes={"header":0,"atoms":1,"edge":2,"second":3,"image":4,"ended":5,"unknown":6}
    for i,r in enumerate(rows):
        ids=r["ids"]
        valid=min(len(ids),HORIZON)
        x[i,:valid]=ids[:valid]
        labels[i,:len(ids)-1]=ids[1:]
        s=Prefix(G)
        masks=Masks(G)
        for t in range(valid):
            legal=masks.allowed_ids(s,HORIZON-t)
            legal_n[i,t]=len(legal)
            allowed[i,t,list(legal)]=True
            role[i,t]=axes[s.phase]
            if t+1<len(ids):
                s.append(G.itos[ids[t+1]])
        sampled.append(np.unique(np.rint(np.linspace(0,valid-1,12)).astype(int)))
    return x,labels,allowed,legal_n,role,sampled,axes


def unpack(part):
    values=torch.tensor([r["energy"] for r in part],device="cuda")[:,None]
    systems=torch.eye(7,device="cuda")[[SYSTEMS.index(r["system"]) for r in part]]
    return values,systems


def forward(m,rows,x,sampled,low_high=True):
    blocks={name:child for name,child in m.named_modules() if name.count(".")==1 and name.startswith(("blocks_1.","blocks_2."))}
    assert len(blocks)>0
    total=[]
    response=[]
    activation=defaultdict(list)
    with torch.inference_mode():
        for start in range(0,len(rows),16):
            deadline()
            part=rows[start:start+16]
            b=torch.tensor(x[start:start+len(part)],device="cuda")
            prop,sym=unpack(part)
            i=[]; j=[]
            for k,idx in enumerate(sampled[start:start+len(part)]):
                i.extend([k]*len(idx))
                j.extend(idx.tolist())
            def save(l):
                def capture(module,args,value):
                    out=value[0] if isinstance(value,tuple) else value
                    activation[l].append(out[i,j].float().cpu().numpy())
                return capture
            hooks=[child.register_forward_hook(save(name)) for name,child in blocks.items()]
            try:
                total.append(m(b,prop=prop,sym=sym)[0].float().cpu().numpy())
            finally:
                for hook in hooks:
                    hook.remove()
            if low_high:
                response.append([m(b,prop=torch.full_like(prop,q),sym=sym)[0].float().cpu().numpy() for q in (-1.35,-.65)])
    both=None if not response else [np.concatenate([r[j] for r in response]) for j in range(2)]
    return np.concatenate(total),{l:np.concatenate(xs) for l,xs in activation.items()},both


def dist(teacher,pred,labels,masks,counts,role):
    out=[]
    ref_profile=defaultdict(list)
    c2_profile=defaultdict(list)
    classes={"index":[STOI[str(i)] for i in G.indices if str(i) in STOI],
             "period":[STOI[t] for t in G.labels]}
    for start in range(0,len(pred),16):
        sl=slice(start,start+16)
        p=torch.tensor(pred[sl],device="cuda")
        q=torch.tensor(teacher[sl],device="cuda")
        a=F.log_softmax(p,dim=-1)
        b=F.log_softmax(q,dim=-1)
        pa=a.exp(); pb=b.exp()
        kl=(pb*(b-a)).sum(-1)
        mask=torch.tensor(masks[sl],device="cuda")
        num=torch.tensor(counts[sl],device="cuda")
        c2=mask.clone()
        c2[:,:,EOS]|=num<=0
        aa=F.log_softmax(p.masked_fill(~c2,float("-inf")),dim=-1)
        bb=F.log_softmax(q.masked_fill(~c2,float("-inf")),dim=-1)
        bb_prob=bb.exp()
        kl2=torch.where(c2,bb_prob*(bb-aa),0).sum(-1)
        h0=-(pa*a).sum(-1)
        h2=-torch.where(c2,aa.exp()*aa,0).sum(-1)
        kl2.masked_fill_(num<2,torch.nan)
        h2.masked_fill_(num<2,torch.nan)
        targets=torch.tensor(labels[sl],device="cuda")
        nll=-a.gather(-1,targets.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        nll.masked_fill_(targets<0,torch.nan)
        v=torch.stack((kl,kl2,h0,h2,pa.max(-1).values,pa.topk(5,dim=-1).values.sum(-1),pa[:,:,EOS],
                       torch.where(mask,pa,0).sum(-1),nll.neg().exp(),nll,
                       pa[:,:,classes["index"]].sum(-1),pa[:,:,classes["period"]].sum(-1)),-1)
        v.masked_fill_(num.unsqueeze(-1)<0,torch.nan)
        out.append(v.cpu().numpy())
        rr=torch.tensor(role[sl],device="cuda")
        for name,phases in (("index",(2,3)),("period",(4,))):
            sel=torch.zeros_like(rr,dtype=torch.bool)
            for j in phases:
                sel|=rr==j
            if sel.any():
                ref_profile[name].append(pa[sel][:,classes[name]].sum(0).cpu().numpy())
                c2_profile[name].append(aa.exp()[sel][:,classes[name]].sum(0).cpu().numpy())
    def probability_profile(val):
        return {k:{G.itos[j]:float(z) for j,z in zip(classes[k],xs/sum(xs),strict=True)}
            for k,v in val.items() if (xs:=np.sum(v,axis=0)).sum()>0}
    return np.concatenate(out),probability_profile(ref_profile),probability_profile(c2_profile)


def mean(z):
    mask=np.isfinite(z)
    return float(z[mask].mean(dtype=np.float64)) if mask.any() else None


def describe(z,sel):
    return dict(n=int(sel.sum()),**{k:mean(z[:,:,i][sel]) for i,k in enumerate(COLUMNS)})


def response(x,y,labels,rows):
    idx=np.maximum(0,labels)[:,:,None]
    def loss(logits):
        normalizer=np.logaddexp.reduce(logits,axis=-1)
        return normalizer-np.take_along_axis(logits,idx,axis=-1).squeeze(-1)
    lo,hi=loss(x),loss(y)
    tagged=[]
    for r,a,b,mask in zip(rows,lo,hi,labels>=0,strict=True):
        tagged.append(dict(id=r["id"],panel=r["panel"],own_energy=r["energy"],nll_low=mean(a[mask]),
                           nll_high=mean(b[mask]),high_minus_low=mean((b-a)[mask])))
    return tagged


def layer_summary(ref,current):
    out={}
    for k,a in ref.items():
        b=current[k]
        tri=(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)).clip(1e-12)
        cosine=np.mean(np.sum(a*b,axis=-1)/tri)
        x=a-a.mean(0); y=b-b.mean(0)
        cross=np.linalg.norm(x.T@y)**2
        denom=np.linalg.norm(x.T@x)*np.linalg.norm(y.T@y)
        out[k]=dict(cosine=float(cosine),cka=float(cross/denom) if denom else None,
                    norm_ratio=float(np.linalg.norm(b)/np.linalg.norm(a)),positions=len(a))
    return out


def parameter_summary(ref,model):
    groups=defaultdict(lambda:[0.,0.,0])
    for k,p in model.named_parameters():
        if k not in ref:
            raise KeyError(k)
        parts=k.split(".")
        orig=ref[k]
        x=p.detach().cpu().float()
        kind=parts[0]
        if kind.startswith("blocks_"):
            layer=".".join(parts[:2])
            atom=".".join(parts[2:])
            kind=next((f"attention.{q}" for q in ("query","key","value","proj") if ".attn." in "."+atom and f".{q}." in "."+atom),
                      "attention" if "attn." in atom else "FFN" if "mlp." in atom else "LayerNorm" if atom.startswith(("ln","norm")) else "other")
            categories=("all",kind,layer,layer+"."+kind)
        else:
            categories=("all",kind)
        a=float((x-orig).square().sum(dtype=torch.float64))
        b=float(orig.square().sum(dtype=torch.float64))
        for sk in categories:
            groups[sk][0]+=a
            groups[sk][1]+=b
            groups[sk][2]+=x.numel()
    return {k:dict(relative=math.sqrt(a)/(math.sqrt(b)+1e-12),delta_l2=math.sqrt(a),reference_l2=math.sqrt(b),params=n)
                for k,(a,b,n) in groups.items()}


def evaluate(steps):
    (OUT/"mechanism").mkdir(exist_ok=True)
    train,_,_,norm,_,_=bootstrap_gpu()
    manifest=OUT/"manifests/prefix_probes.json"
    frozen=(OUT/"manifests/prefix_probes.sha256").read_text().split()[0]
    assert sha(manifest)==frozen
    rows=read(manifest)
    x,y,masks,nlegal,roles,sampled,axes=tape(rows)
    base,holder,identity=model_for("A0",0,norm)
    orig={k:p.detach().cpu().float().clone() for k,p in base.named_parameters()}
    log0,hid0,c0=forward(base,rows,x,sampled)
    del base,holder
    independent=[r for r in read(OLD/"mechanism/independent_encoding.json") if r["status"]=="OK"]
    initial_heads={}
    plan=[("A0",0),*((a,s) for s in steps for a in ARMS)]
    for a,step in plan:
        deadline()
        case=f"{a}s{step:04}"
        out=OUT/"mechanism"/f"{case}.json"
        if out.exists():
            assert read(out)["probe_sha"]==frozen
            continue
        if a=="A0":
            logits,hid,cv=log0,hid0,c0
            drift={}
            head={}
            w=identity
        else:
            m,holder,w=model_for(a,step,norm)
            drift=parameter_summary(orig,m)
            model_ids={id(v) for v in m.parameters()}
            extra={k:p.detach().cpu().float() for k,p in holder.named_parameters() if id(p) not in model_ids}
            if extra and a not in initial_heads:
                path=checkpoint(a,0)
                checks=read(OUT/"manifests/checkpoints.json")
                assert sha(path)==checks[str(path.relative_to(OLD))]["sha256"]
                initial=torch.load(path,weights_only=True,map_location="cpu")
                assert initial["step"]==0
                initial_heads[a]={k:initial["model"][k].float().clone() for k in extra}
                del initial
            head={k:dict(parameters=p.numel(),norm=float(p.norm()),
                         relative_delta=float((p-initial_heads[a][k]).norm()/(initial_heads[a][k].norm()+1e-12)))
                  for k,p in extra.items()}
            logits,hid,cv=forward(m,rows,x,sampled)
            if step==250:
                probes,quality=probe_eval(m,norm,train,independent)
                dump(OUT/"mechanism"/f"linear_{case}.json",dict(rows=probes,summary=quality))
            del m,holder
            torch.cuda.empty_cache()
        z,raw_profile,c2_profile=dist(log0,logits,y,masks,nlegal,roles)
        target=(y>=0)
        stats=dict(global_=describe(z,target),
                   panels={p:describe(z,target & np.asarray([r["panel"]==p for r in rows])[:,None])
                           for p in sorted({r["panel"] for r in rows})},
                   roles={k:describe(z,roles==v) for k,v in axes.items()},
                   positions={str(a):describe(z,target & (np.arange(x.shape[1])[None,:]>=a) & (np.arange(x.shape[1])[None,:]<a+50))
                              for a in range(0,x.shape[1],50)})
        loc=OUT/"mechanism"/f"position_{case}.npz"
        np.savez_compressed(loc,metric=z,nlegal=nlegal,role=roles,label=y,columns=np.array(COLUMNS))
        dump(out,dict(probe_sha=frozen,weight_sha=w,stats=stats,
            valid_predictors=int(target.sum()),empty=int(((nlegal==0)&target).sum()),
            singleton=int(((nlegal==1)&target).sum()),target_outside_legal=int(((y>=0)&~np.take_along_axis(masks,np.maximum(y,0)[:,:,None],axis=-1).squeeze(-1)).sum()),
            raw_profile=raw_profile,c2_profile=c2_profile,parameter_drift=drift,new_heads=head,
            layer_similarity=layer_summary(hid0,hid),conditional_response=response(*cv,y,rows)))
        print("PROBE",case,stats["global_"],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("prepare","evaluate"))
    p.add_argument("steps",type=int,nargs="*")
    a=p.parse_args()
    if a.mode=="prepare":
        prepare()
    else:
        evaluate(a.steps)
