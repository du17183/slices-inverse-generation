"""Per-decision replay probabilities, exact mask decomposition and blind intervention selection."""
from collections import Counter,defaultdict
import argparse
import math

import numpy as np
from scipy.special import softmax
import torch

from core38 import (BLOCKS,COMPONENTS,DATA,EOS,HERE,INTERACTIONS,N,PRIMARY,RUN,T,VOCAB,
                    csv_out,digest,dump,probabilities,read,seed_for,stream,write_lines)


def summary(p):
    a=np.sort(p,axis=-1)
    n=(a>0).sum(-1)
    entropy=-(a*np.log(np.maximum(a,1e-30))).sum(-1)
    indexes=np.arange(1,a.shape[1]+1)
    gini=(a*(2*indexes-a.shape[1]-1)).sum(-1)/a.shape[1]
    return dict(entropy=entropy,neff=np.exp(entropy),top1=a[:,-1],top2=a[:,-2],margin=a[:,-1]-a[:,-2],
                gini=gini,top10=a[:,-10:].sum(-1),support=n)


def metrics_for_mask(z, full, mask):
    valid=mask.any(-1)
    p=np.zeros_like(z)
    value=np.full(len(z),np.nan)
    if valid.any():
        p[valid]=softmax(np.where(mask[valid],z[valid]/T,-np.inf),axis=-1)
        h=summary(p[valid])["entropy"]
        d=mask[valid].sum(-1)
        value[valid]=np.divide(h,np.log(d),out=np.zeros_like(h),where=d>1)
    top=np.where(valid,p.argmax(-1),-1)
    return np.column_stack((mask.sum(-1),(full*mask).sum(-1),value,top,
                           np.sort(p,axis=-1)[:,-1]-np.sort(p,axis=-1)[:,-2]))


def event_group(row):
    groups=[row["decision_class"]]
    if row["state"]["eos_legal"]:
        groups.append("EOS")
    return groups


def aggregate(rows, mode):
    report=[]
    for (arm,name),members in sorted(rows.items()):
        if len(members)<1:
            continue
        for key in sorted({f for sums, _ in members.values() for f in sums}):
            totals=[]
            for (block,sid),(means,counts) in members.items():
                if counts.get(key):
                    totals.append((block,means[key],counts[key]))
            if not totals:
                continue
            blocks=defaultdict(list)
            for block,s,n in totals:
                blocks[block].append((s,n))
            rng=np.random.default_rng(seed_for("cluster",arm,name))
            sets=defaultdict(list)
            for block,stat in blocks.items():
                sets[block.rsplit("_",1)[0]].append(np.sum(stat,axis=0))
            n_draw=2000
            sb=np.zeros((n_draw,2))
            for stat in sets.values():
                arr=np.asarray(stat)
                idx=rng.integers(len(arr),size=(n_draw,len(arr)))
                sb+=arr[idx].sum(axis=1)
            a=sum(x[1] for x in totals)
            b=sum(x[2] for x in totals)
            vals=sb[sb[:,1]>0,0]/sb[sb[:,1]>0,1]
            report.append(dict(arm=arm,event=name,metric=key,mean=a/b,lo=float(np.quantile(vals,.025)),hi=float(np.quantile(vals,.975)),
                               requests=len(totals),positions=int(b),blocks=len(blocks),group=mode))
    return report


def add_stats(dest,key,position,fields):
    s,n=dest[key].setdefault(position,(defaultdict(float),Counter()))
    for a,b in fields.items():
        if b is not None and math.isfinite(b):
            s[a]+=float(b)
            n[a]+=1


def select_counterfactual(candidates):
    all_support={name:set() for name in PRIMARY}
    for (cp,kind),rr in candidates.items():
        if rr:
            all_support[kind].add(cp)
    eligible={name for name,set_ in all_support.items() if len(set_)>=6}
    chosen=[]
    provenance={}
    for cp in sorted({BLOCKS[block]["run"] for block in BLOCKS}):
        coverage=[]
        excludes=set()
        for kind in PRIMARY:
            if kind not in eligible:
                continue
            pool=sorted(candidates[cp,kind],key=lambda r:(r["top1"],r["sample_id"],r["position"]))
            for branch in ("concentrated","higher_relative_entropy"):
                ranked=sorted(pool,key=(lambda r:(-r["top1"],r["tiebreak"])) if branch=="concentrated" else
                               (lambda r:(-r["entropy_norm"],r["tiebreak"])))
                found=next((r for r in ranked if r["sample_id"] not in excludes),None)
                if found is None:
                    continue
                excludes.add(found["sample_id"])
                coverage.append(dict(found,stratum=branch))
        backup=sorted([r for kind in eligible for r in candidates[cp,kind]],key=lambda r:r["tiebreak"])
        for x in backup:
            if len(coverage)>=10:
                break
            if x["sample_id"] not in excludes:
                excludes.add(x["sample_id"])
                coverage.append(dict(x,stratum="eligible_fill"))
        provenance[cp]=Counter(r["category"] for r in coverage)
        chosen.extend(coverage)
    for i,r in enumerate(chosen):
        r["prefix_id"]=f"P38F:{i:03d}"
        r["seeds"]=[seed_for("counterfactual",r["sample_id"],r["position"],j) for j in range(2)]
    all_seeds=[s for r in chosen for s in r["seeds"]]
    assert len(all_seeds)==len(set(all_seeds))
    assert len(chosen)<=90
    dump(DATA/"counterfactual_selection.json",dict(positions=chosen,support_checkpoints={k:sorted(v) for k,v in all_support.items()},
         eligibility=sorted(eligible),by_checkpoint=provenance,planned_branches=sum(len(r["alternatives"]) *2+2 for r in chosen)))
    print("CF prespecified selection",len(chosen),"events",sorted(eligible),flush=True)


def main():
    replay=read(DATA/"replay_receipt.json")
    catalog={r["sample_id"]:r for r in stream(DATA/"request_manifest.jsonl.gz")}
    lock={}
    raw_stats=defaultdict(dict)
    action_stats=defaultdict(dict)
    quartile=defaultdict(dict)
    mask_stats=defaultdict(dict)
    descriptive=defaultdict(list)
    candidates=defaultdict(list)
    validations=Counter()
    stage=defaultdict(list)
    for block in replay["batches"]:
        arm,bl=block["arm"],block["block"]
        cp=BLOCKS[bl]["run"]
        p=HERE/block["path"]
        assert digest(p)==block["sha256"]
        rows=list(stream(DATA/"events"/arm/f"{bl}.jsonl.gz"))
        with np.load(p,allow_pickle=False) as data:
            z=data["logits"].copy()
            p0=data["p0"].copy()
            qmask=data["p2_mask"].copy()
            q=data["p2"].copy()
            legal=data["legal"].copy()
            prefer=data["token_ids"].copy()
        assert len(rows)==len(z) and np.all(prefer==[r["token_id"] for r in rows])
        p1=softmax(z,axis=-1)
        full=softmax(z/T,axis=-1)
        n=legal.sum(-1)
        legal1=(p1*legal).sum(-1)
        legalT=(full*legal).sum(-1)
        legalC0=(p0*legal).sum(-1)
        sm={name:summary(a) for name,a in (("raw",p1),("tempered",full),("C0",p0),("mask",qmask),("C2",q))}
        valid=np.flatnonzero(n)
        a=np.arange(len(rows))
        assert np.isfinite(z).all() and np.allclose(p0.sum(-1),1.,atol=2e-6,rtol=0)
        assert not np.any(q[~legal]) and not np.any(qmask[~legal]) and np.allclose(q[valid].sum(-1),1.,atol=2e-6,rtol=0)
        local_bool=np.zeros((len(rows),N),dtype=bool)
        strips=np.zeros((len(rows),len(COMPONENTS),N),dtype=bool)
        outcome=[]
        for i,r in enumerate(rows):
            local_bool[i,r["legal"]]=True
            if r["components"] is not None:
                for j,lst in enumerate(r["components"]):
                    strips[i,j,lst]=True
            if r["validated"]:
                validations[arm]+=1
                native=probabilities(torch.from_numpy(z[i:i+1])).numpy()[0]
                np.testing.assert_allclose(native,p0[i],rtol=2e-5,atol=2e-6)
                if n[i]:
                    native=probabilities(torch.from_numpy(z[i:i+1]),torch.from_numpy(legal[i:i+1])).numpy()[0]
                    np.testing.assert_allclose(native,q[i],rtol=2e-5,atol=2e-6)
        assert np.array_equal(local_bool,legal)
        validfor=np.array([r["components"] is not None for r in rows])
        strips=strips[validfor]
        zz,ff=z[validfor],full[validfor]
        allmask=strips.all(1)
        statfull=metrics_for_mask(zz,ff,np.ones_like(allmask))
        statall=metrics_for_mask(zz,ff,allmask)
        attrs={}
        for j,key in enumerate(COMPONENTS):
            attrs["add_"+key]=metrics_for_mask(zz,ff,strips[:,j])-statfull
            attrs["omit_"+key]=metrics_for_mask(zz,ff,np.delete(strips,j,axis=1).all(1))-statall
            for t0,t1 in INTERACTIONS:
                if key==t0:
                    k=COMPONENTS.index(t1)
                    joint=metrics_for_mask(zz,ff,strips[:,j]&strips[:,k])-statfull
                    xa=metrics_for_mask(zz,ff,strips[:,k])-statfull
                    attrs["inter_"+t0+"+"+t1]=joint-attrs["add_"+key]-xa
        j=0
        for i,r in enumerate(rows):
            sid=r["sample_id"]
            qtr=min(3,4*r["position"]//r["sequence_length"])
            fields={"legal_N":int(n[i]),"legal_mass_raw":float(legal1[i]),"legal_mass_T":float(legalT[i]),
                    "legal_mass_C0":float(legalC0[i]),"max_rank":int(z[i].argmax()),"selection_prob":
                    float((p0 if arm=="C0" else q)[i,prefer[i]])}
            for name,x in sm.items():
                for typ,y in x.items():
                    fields[name+"_"+typ]=float(y[i]) if name not in ("C2","mask") or n[i] else None
            fields["mask_Hnorm"]=fields["mask_entropy"]/math.log(n[i]) if n[i]>1 else (0.0 if n[i]==1 else None)
            fields["C2_Hnorm"]=fields["C2_entropy"]/math.log(n[i]) if n[i]>1 else (0.0 if n[i]==1 else None)
            fields["removed_mass_raw"]=1-fields["legal_mass_raw"]
            fields["removed_mass_T"]=1-fields["legal_mass_T"]
            fields["top1_blocked"]=int(not legal[i,z[i].argmax()])
            fields["top1_changed"]=int(p0[i].argmax()!=q[i].argmax()) if n[i] else None
            fields["C2_top1_ge90"]=int(fields["C2_top1"]>=.9) if n[i] else None
            fields["raw_top1_ge90"]=int(fields["raw_top1"]>=.9)
            if arm=="C2":
                assert fields["selection_prob"]>0
            # decision opportunity and sampled event are distinct.
            keys=event_group(r)
            for key in ("ALL",*keys):
                add_stats(raw_stats,(arm,key),(bl,sid),fields)
                descriptive[arm,key].append(int(n[i]))
            add_stats(action_stats,(arm,r["token_role"]),(bl,sid),fields)
            if catalog[sid]["full_reconstruction"]:
                add_stats(quartile,(arm,str(qtr)),(bl,sid),fields | {"action_"+label:int(r["token_role"]==label) for label in ("Header","Node","U","V","Periodic","Other","EOS")})
                stage[sid].append([qtr,fields["mask_neff"],fields["removed_mass_T"],r["state"]["edge_count"],r["state"]["n"],fields["C2_margin"]])
            if validfor[i]:
                feat={}
                for name,an in attrs.items():
                    for ix,measure in enumerate(("N","mass","Hnorm","argmax_index_delta_not_for_inference","margin")):
                        if ix!=3:
                            feat[name+"_"+measure]=float(an[j,ix])
                    if not name.startswith("inter_"):
                        feat[name+"_argmax_changed"]=int(an[j,3]!=0)
                j+=1
                for key in ("ALL",*keys):
                    add_stats(mask_stats,(arm,key),(bl,sid),feat)
            top_intervene=(arm=="C2" and n[i]>1 and np.count_nonzero(q[i])>1)
            if top_intervene:
                klass="EOS" if r["state"]["eos_legal"] and q[i,EOS]>0 else r["token_role"]
                if klass in PRIMARY:
                    allowed=np.flatnonzero(q[i]>0)
                    allow=sorted((int(v) for v in allowed if v!=int(prefer[i])),key=lambda v:(-q[i,v],v))
                    if klass=="EOS":
                        alt=([EOS] if prefer[i]!=EOS else [])+[v for v in allow if v!=EOS]
                        if len(alt)>2:
                            alt=[alt[0],alt[-1]]
                    elif len(allow)>1:
                        alt=[allow[0],allow[-1]]
                    else:
                        alt=allow
                    if alt:
                        candidates[cp,klass].append(dict(category=klass,checkpoint=cp,block=bl,sample_id=sid,
                            position=r["position"],reference=int(prefer[i]),alternatives=alt,state=r["state"],n_legal=int(n[i]),
                            top1=float(q[i].max()),entropy_norm=float(fields["C2_Hnorm"]),condition=catalog[sid]["condition"],
                            target_system=catalog[sid]["target_system"],weight_sha=catalog[sid]["weight_sha"],
                            tape=block["path"],tape_index=i,tiebreak=seed_for(sid,r["position"]),
                            original_probability={str(u):float(full[i,u]) for u in [int(prefer[i]),*alt]},
                            c2_probability={str(u):float(q[i,u]) for u in [int(prefer[i]),*alt]}))
            for name,vec in sm.items():
                if name=="C2" and n[i]==0:
                    continue
                arr=(p1 if name=="raw" else full if name=="tempered" else p0 if name=="C0" else qmask if name=="mask" else q)[i]
                ranked=np.argsort(-arr,kind="stable")[:2]
                fields[name+"_ranked_ids"]=[int(k) for k in ranked if arr[k]>0]
            # Component traces stay in the source sidecar. Other features are linked by sample and position.
            r.pop("components")
            r.pop("legal")
            outcome.append(dict(**r,**fields,block=bl,checkpoint=cp,progress_quartile=qtr))
        path=DATA/"decision_metrics"/arm/f"{bl}.jsonl.gz"
        write_lines(path,outcome)
        print("probability",arm,bl,len(rows),flush=True)
    assert sum(validations.values())>=500
    for name,data in (("probability_by_opportunity",raw_stats),("probability_by_actual_token",action_stats),
                      ("progress_successful",quartile),("component_effects",mask_stats)):
        csv_out(DATA/f"{name}.csv",aggregate(data,name))
    dist=[]
    for (arm,event),x in descriptive.items():
        v=np.array(x)
        dist.append(dict(arm=arm,event=event,n=len(v),mean=float(v.mean()),p50=float(np.quantile(v,.5)),
                         p90=float(np.quantile(v,.9)),minimum=int(v.min()),maximum=int(v.max()),
                         empty=int((v==0).sum()),singleton=int((v==1).sum())))
    csv_out(DATA/"legal_support_distribution.csv",dist)
    select_counterfactual(candidates)
    dump(DATA/"replayed_probability_receipt.json",dict(audited_positions=validations,total=sum(x["stored_positions"] for x in replay["batches"])))
    dump(DATA/"stage_covariates.json",stage)


if __name__=="__main__":
    main()
