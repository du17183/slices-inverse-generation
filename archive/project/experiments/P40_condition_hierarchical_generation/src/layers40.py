"""Paired activation, probability, and teacher-forced likelihood diagnostics."""
from collections import defaultdict

import numpy as np
from scipy.special import log_softmax
from scipy.stats import spearmanr

from core40 import DATA,HERE,VALUES,csv_out,digest,dump,read,seed_for


def mean_stats(x,key):
    a=np.asarray(x,dtype=float)
    good=a[np.isfinite(a)]
    if not len(good):
        return dict(mean=None,ci=None,n=0)
    draws=np.random.default_rng(seed_for("probe-ci",key)).integers(len(good),size=(5000,len(good)))
    return dict(mean=float(good.mean()),ci=np.quantile(good[draws].mean(1),[.025,.975]).tolist(),n=len(good))


def var_logits(lhs,rhs):
    lx=log_softmax(lhs,axis=-1)
    ly=log_softmax(rhs,axis=-1)
    a,b=np.exp(lx),np.exp(ly)
    middle=np.logaddexp(lx,ly)-np.log(2.)
    topx=np.argpartition(-a,4,axis=-1)[:,:5]
    topy=np.argpartition(-b,4,axis=-1)[:,:5]
    inter=(topx[:,:,None]==topy[:,None,:]).any(2).sum(1)
    return {"logit_rms":np.sqrt(np.mean((lhs-rhs)**2,axis=-1)),
            "kl_left_to_right":(a*(lx-ly)).sum(-1),
            "symmetric_kl":((a-b)*(lx-ly)).sum(-1)/2,
            "JSD":.5*((a*(lx-middle)).sum(-1)+(b*(ly-middle)).sum(-1)),
            "TV":.5*np.abs(a-b).sum(-1),"top1_change":a.argmax(1)!=b.argmax(1),
            "top5_jaccard":inter/(10-inter)}


def process(record):
    kind=record["kind"]
    frame=[]
    details=[]
    likelihood=[]
    layer_stats=defaultdict(list)
    metrics=defaultdict(list)
    calib=[]
    controls=("T20","T15","T10","T05")
    comp=(("T05","T20"),("T10","T15"),("truth","train_mean"),("truth","shuffled"),("T10","zero_input"),("train_mean","zero_input"))
    for item in record["batches"]:
        path=HERE/item["path"]
        assert digest(path)==item["sha256"]
        with np.load(path,allow_pickle=False) as arc:
            z=arc["logits"].astype(float)
            hidden=arc["hidden"]
            labels=arc["variants"].tolist()
            layers=arc["layers"].tolist()
            positions=arc["anchors"]
            events=arc["events"].tolist()
            obs=arc["target_ids"]
            lengths=arc["lengths"]
        for j,row in enumerate(item["rows"]):
            n=int(lengths[j])
            x=z[:,j,:n]
            tar=obs[j,:n]
            lp=log_softmax(x,axis=-1)[:,np.arange(n),tar]
            counts=np.array([abs(row["energy"]-VALUES[t]) for t in controls])
            near=controls[int(counts.argmin())]
            far=controls[int(counts.argmax())]
            den=(lp[labels.index(near)]-lp[labels.index(far)])
            f=lp[labels.index("T05")]-lp[labels.index("T20")]
            calib.append(dict(kind=kind,group=row["group"],energy=row["energy"],near=near,far=far,
                               near_minus_far=float(den.mean()),T05_minus_T20=float(f.mean()),
                               true_minus_shuffled=float((lp[labels.index("truth")]-lp[labels.index("shuffled")]).mean())))
            for variant,vec in zip(labels,lp,strict=True):
                roles=np.array(row["roles"])
                for role in ("ALL","Node","U","V","periodic","EOS","Header","Other"):
                    keep=np.ones(n,dtype=bool) if role=="ALL" else roles==role
                    if not keep.any():
                        continue
                    v=vec[keep]
                    likelihood.append(dict(kind=kind,group=row["group"],system=row["system"],energy=row["energy"],case=variant,
                                           role=role,positions=len(v),total_logp=float(v.sum()),mean_logp=float(v.mean())))
            for a,b in comp:
                ia,ib=labels.index(a),labels.index(b)
                p=var_logits(x[ia],x[ib])
                roles=np.array(row["roles"])
                for role in ("ALL","Node","U","V","periodic","EOS","Header","Other"):
                    q=np.ones(n,dtype=bool) if role=="ALL" else roles==role
                    if not q.any():
                        continue
                    for k,v in p.items():
                        metrics[a,b,role,k].append(float(v[q].mean()))
                # Location zero is the condition/model prefix slot. Missing role anchors are separately masked.
                st=hidden[ia,j].astype(np.float64)
                en=hidden[ib,j].astype(np.float64)
                rms_a=np.sqrt((st**2).mean(-1))
                rms_b=np.sqrt((en**2).mean(-1))
                diff=np.sqrt(((st-en)**2).mean(-1))
                cos=(st*en).sum(-1)/np.maximum(np.linalg.norm(st,axis=-1)*np.linalg.norm(en,axis=-1),1e-14)
                for k,layer in enumerate(layers):
                    for position,name in enumerate(("condition_slot",*events)):
                        if position>0 and positions[j,position-1]<0:
                            continue
                        dx=float(diff[k,position])
                        norm=max(1e-14,.5*(rms_a[k,position]+rms_b[k,position]))
                        layer_stats[a,b,layer,name,"RMSdiff"].append(dx)
                        layer_stats[a,b,layer,name,"L2"].append(dx*np.sqrt(hidden.shape[-1]))
                        layer_stats[a,b,layer,name,"relative_RMS"].append(dx/norm)
                        layer_stats[a,b,layer,name,"cosine"].append(float(cos[k,position]))
                        layer_stats[a,b,layer,name,"hidden_RMS"].append(norm)
    for (a,b,event,key),v in metrics.items():
        details.append(dict(kind=kind,a=a,b=b,event=event,metric=key,**mean_stats(v,[kind,a,b,event,key])))
    for (a,b,layer,position,k),v in layer_stats.items():
        frame.append(dict(kind=kind,a=a,b=b,layer=layer,position=position,metric=k,**mean_stats(v,[kind,a,b,layer,position,k])))
    prop=[x["energy"] for x in calib]
    pref=[x["T05_minus_T20"] for x in calib]
    value=dict(n=len(calib),which=kind,near_minus_far=mean_stats([x["near_minus_far"] for x in calib],[kind,"near_far"]),
        true_minus_shuffled=mean_stats([x["true_minus_shuffled"] for x in calib],[kind,"truth_shuffle"]),
        property_loglikelihood_order_rho=float(spearmanr(prop,pref).statistic))
    return dict(layers=frame,metrics=details,likelihood=likelihood,per_row=calib,summary=value)


def main():
    probes=read(DATA/"teacher_probe_receipt.json")
    merged=[]
    for item in probes:
        merged.append(process(item))
    for k in ("layers","metrics","likelihood","per_row"):
        csv_out(DATA/f"teacher_{k}.csv",sum([t[k] for t in merged],[]))
    dump(DATA/"teacher_summary.json",[t["summary"] for t in merged])
    print([t["summary"] for t in merged],flush=True)


if __name__=="__main__":
    main()
