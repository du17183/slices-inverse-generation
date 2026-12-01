"""Train Gaussian future-energy heads on group-disjoint SLICES prefixes."""
from collections import defaultdict
import math
import os
import time

import numpy as np
from scipy.special import ndtr
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor
import torch
from torch import nn
from torch.nn import functional as F

from io28 import HERE,P27,PLAN,CENTER,HALF,BOS,EOS,STOI,rows,csv_out,dump,read,digest
from features28 import base
from proxy_audit28 import confidence,conformal
from proxy_inference28 import split_groups
from model27 import model,read_weight,unset_condition

CPU_THREADS=12


def prep(grouped):
    result={}
    for name,group in grouped.items():
        prefix=[]
        for row in group:
            tokens=row["SLICES"].split()
            for f in PLAN["prefix_fractions"]:
                words=tokens[:max(1,math.floor(len(tokens)*f))]
                prefix.append(dict(group=row["Group_ID"],fraction=f,energy=float(row["Energy"]),words=words,
                                   ids=[BOS,*[STOI[w] for w in words]],length=len(words)))
        result[name]=prefix
    return result


def norm_group(length):
    if length<=32:
        return "1-32"
    if length<=64:
        return "33-64"
    if length<=128:
        return "65-128"
    return "129+"


def pack(ids):
    length=torch.tensor([len(x) for x in ids])
    padded=torch.tensor([x+[EOS]*(int(length.max())-len(x)) for x in ids])
    return padded,length


class GRUHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(len(STOI),32)
        self.rec=nn.GRU(32,64,batch_first=True)
        self.head=nn.Linear(64,2)

    def forward(self,ids,lens):
        hidden,_=self.rec(self.emb(ids))
        return self.head(hidden[torch.arange(len(ids)),lens-1])


class FeatureHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer=nn.Linear(512,2)

    def forward(self,x):
        return self.layer(x)


def gaussian(value):
    return value[:,0],F.softplus(value[:,1])+0.04


def weight_snapshot(path,net):
    tmp=path.with_suffix(".partial")
    torch.save(net.state_dict(),tmp)
    tmp.rename(path)


@torch.inference_mode()
def features(grouped,weight):
    net=model().eval()
    net.load_state_dict(read_weight(weight),strict=True)
    get=[]
    hook=net.ln_f.register_forward_hook(lambda m,arg,out:get.append(out.detach()))
    out={}
    with unset_condition(net):
        # Check the actual contextual readout and BOS alignment.
        probe=grouped["fit"][0]["ids"]
        t=torch.tensor([probe])
        p=torch.zeros((1,1))
        s=torch.zeros((1,7))
        net(t,prop=p,sym=s)
        a=get.pop()[0]
        mutated=t.clone()
        mutated[0,-1]=(int(mutated[0,-1])+1)%len(STOI)
        net(mutated,prop=p,sym=s)
        b=get.pop()[0]
        assert torch.allclose(a[:-1],b[:-1],rtol=0,atol=1e-6)
        for key,recs in grouped.items():
            order=sorted(range(len(recs)),key=lambda i:len(recs[i]["ids"]))
            storage=torch.empty((len(recs),512))
            for j in range(0,len(order),32):
                ii=order[j:j+32]
                x,lens=pack([recs[i]["ids"] for i in ii])
                net(x,prop=torch.zeros((len(x),1)),sym=torch.zeros((len(x),7)))
                # LN includes a condition prefix. At position lens we therefore get the final real token.
                storage[ii]=get.pop()[torch.arange(len(x)),lens]
                if j%1024==0:
                    print("D3 contextual prefixes",key,j,len(order),flush=True)
            out[key]=storage
    hook.remove()
    assert not get
    return out


def learn_heads(net,name,grouped,context=None):
    ref=grouped["fit"]
    avg=float(np.mean([r["energy"] for r in ref]))
    sd=float(np.std([r["energy"] for r in ref]))
    y=torch.tensor([(r["energy"]-avg)/sd for r in ref],dtype=torch.float32)
    opt=torch.optim.AdamW(net.parameters(),lr=.002 if name=="D2" else .001,weight_decay=.002)
    optimizer_rng=np.random.default_rng(PLAN["seed"])
    epoch_loss=[]
    epochs=8 if name=="D2" else 14
    for epoch in range(epochs):
        net.train()
        order=optimizer_rng.permutation(len(ref)).tolist()
        errors=0.
        for l in range(0,len(order),96):
            ix=order[l:l+96]
            opt.zero_grad(set_to_none=True)
            value=(net(*pack([ref[i]["ids"] for i in ix])) if context is None else net(context["fit"][ix]))
            mean,sigma=gaussian(value)
            loss=(torch.log(sigma)+.5*((y[ix]-mean)/sigma).square()).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.0,error_if_nonfinite=True)
            opt.step()
            errors+=float(loss.detach())*len(ix)
        epoch_loss.append(errors/len(ref))
        print(name,"epoch",epoch+1,epoch_loss[-1],flush=True)
    weight_snapshot(HERE/"data"/f"{name}_prefix.pt",net)
    series={}
    net.eval()
    with torch.inference_mode():
        for k in ("calibration","validation"):
            recs=grouped[k]
            means=[]
            scales=[]
            for j in range(0,len(recs),96):
                x=recs[j:j+96]
                value=net(*pack([r["ids"] for r in x])) if context is None else net(context[k][j:j+96])
                p,s=gaussian(value)
                means.extend((p*sd+avg).tolist())
                scales.extend((s*sd).tolist())
            series[k]=(np.array(means),np.array(scales))
    return series,dict(train_mean=avg,train_sd=sd,train_nll_no_constant=epoch_loss,
                       weights=str((HERE/"data"/f"{name}_prefix.pt").relative_to(HERE)))


def baseline(grouped,mode):
    prepared={k:np.asarray([base(r["words"],mode) for r in rs]) for k,rs in grouped.items()}
    model=ExtraTreesRegressor(n_estimators=128,min_samples_leaf=5,random_state=PLAN["seed"],
         max_features=.85,n_jobs=8)
    model.fit(prepared["fit"],[r["energy"] for r in grouped["fit"]])
    return {k:(model.predict(prepared[k]),np.ones(len(prepared[k]))) for k in ("calibration","validation")}


def calibration(grouped,pred):
    cal=grouped["calibration"]
    means,std=pred["calibration"]
    e=np.array([r["energy"] for r in cal])
    resid=(e-means)/std
    factors={}
    for k in ("1-32","33-64","65-128","129+"):
        selected=np.array([norm_group(r["length"])==k for r in cal])
        a=resid[selected] if selected.sum()>=24 else resid
        factor=max(.08,float(np.sqrt(np.mean(a*a))))
        conformal_radius=conformal(np.abs(a)/factor)
        factors[k]=dict(sigma_factor=factor,radius_80=conformal_radius,cal_n=int(selected.sum()))
    ans=[]
    val=grouped["validation"]
    for row,mean,sigma in zip(val,*pred["validation"],strict=True):
        b=factors[norm_group(row["length"])]
        y=row["energy"]
        s=float(sigma*b["sigma_factor"])
        p=float(np.clip(ndtr((CENTER+HALF-mean)/s)-ndtr((CENTER-HALF-mean)/s),1e-8,1-1e-8))
        hit=abs(y-CENTER)<=HALF
        q=s*b["radius_80"]
        ans.append(dict(group=row["group"],fraction=row["fraction"],length=row["length"],target=y,mean=float(mean),
               sigma=s,prob_in_window=p,actual_in_window=hit,abs_error=abs(y-mean),
               brier=(p-hit)**2,nll=.5*math.log(2*math.pi*s*s)+.5*((y-mean)/s)**2,
               covered_80=abs(y-mean)<=q,interval_width_80=2*q))
    return ans,factors


def summarize(items):
    if not items:
        raise ValueError("empty prefix evaluation group")
    avg=lambda key:float(np.mean([r[key] for r in items]))
    brier=avg("brier")
    ece=0.
    reliability=[]
    for lo,hi in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:]):
        block=[r for r in items if lo<=r["prob_in_window"]<hi]
        if block:
            p=float(np.mean([r["prob_in_window"] for r in block]))
            a=float(np.mean([r["actual_in_window"] for r in block]))
            ece+=len(block)/len(items)*abs(p-a)
            reliability.append(dict(lo=float(lo),hi=float(hi),n=len(block),pred=p,actual=a))
    return dict(n=len(items),mae=avg("abs_error"),nll=avg("nll"),brier=brier,ece=ece,
                coverage_80=avg("covered_80"),sigma=avg("sigma"),width=avg("interval_width_80"),
                mean_event_probability=avg("prob_in_window"),event_frequency=avg("actual_in_window"),
                reliability=reliability)


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    torch.set_num_threads(CPU_THREADS)
    torch.manual_seed(PLAN["seed"])
    start=time.monotonic()
    groups=prep(split_groups())
    gun=groups["validation"]
    stages={}
    predictions={}
    learned={}
    weight=P27/"runs/42/pretrain/model.pt"
    condition=read(weight.parent/"training.json")
    assert condition["supervised_tokens"]==0 and digest(weight)==condition["weight_sha256"]
    ss=features(groups,weight)
    for name in ("D0","D1","D2","D3"):
        current=time.monotonic()
        if name in {"D0","D1"}:
            result=baseline(groups,"composition" if name=="D0" else "prefix_length")
        else:
            result,learned[name]=learn_heads(GRUHead() if name=="D2" else FeatureHead(),
                             name,groups,None if name=="D2" else ss)
        ps,cal=calibration(groups,result)
        per={str(f):summarize([p for p in ps if p["fraction"]==f]) for f in PLAN["prefix_fractions"]}
        for p in ps:
            p["model"]=name
        predictions[name]=ps
        stages[name]=dict(summary=per,calibration=cal,wall_s=time.monotonic()-current)
    gate={}
    g=PLAN["prefix_gate"]
    for name in ("D2","D3"):
        details={}
        for f in PLAN["prefix_fractions"]:
            group_for={k:{p["group"]:p for p in v if p["fraction"]==f} for k,v in predictions.items()}
            ranks=sorted(group_for[name])
            assert len(ranks)==238 and all(set(ranks)==group_for[x].keys() for x in ("D0","D1"))
            results={}
            for m in ("D0","D1"):
                results[m]={key:confidence([group_for[name][k][key] for k in ranks],
                                 [group_for[m][k][key] for k in ranks]) for key in ("abs_error","brier")}
            cov=stages[name]["summary"][str(f)]["coverage_80"]
            ok=(all(v["abs_error"][0]<=-g["min_mae_gain"] and v["abs_error"][2]<0 and
                    v["brier"][0]<=-g["min_brier_gain"] and v["brier"][2]<0 for v in results.values())
                and g["calibration_coverage_min"]<=cov<=g["calibration_coverage_max"])
            details[str(f)]=dict(pass_gate=ok,comparisons=results,coverage=cov)
        gate[name]=dict(pass_gate=details["0.5"]["pass_gate"] and details["0.9"]["pass_gate"],detail=details)
    csv_out(HERE/"data"/"prefix_validation_predictions.csv",[p for v in predictions.values() for p in v])
    dump(HERE/"data"/"prefix_results.json",dict(models=stages,gate=gate,
         n={k:len(v)//4 for k,v in groups.items()},frozen_backbone_sha=digest(weight),learned=learned,
         gauss_output_only=True,validation_groups=len(gun)//4,total_wall_s=time.monotonic()-start))
    print("CPU FUDGE discriminator gate",{k:v["pass_gate"] for k,v in gate.items()},flush=True)


if __name__=="__main__":
    main()
