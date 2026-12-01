"""Nested crystal-group OOF difficulty and common batches for all P30-B arms."""
from collections import defaultdict,Counter
import sys

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from io30 import D,EXP,HERE,P22,P27,SEEDS,csv_out,digest,dump,jsonl,read,rows

sys.path.insert(0,str(P22/"src"))
from eos_analysis import features
from curriculum import controlled_order, spread

VALIDATION = 238
ROSTER = HERE/"data"


def build_schedule(train,difficulty,seed):
    rng=np.random.default_rng(221122300+seed)
    out=[]
    lens=np.array([len(r["SLICES"].split())+1 for r in train])
    ns=np.array([r["n_atoms"] for r in train])
    groups=np.array([r["Group_ID"] for r in train])
    assert len(groups)==1847 and len(set(groups))==1847
    for epoch in range(3):
        sizes=rng.permutation([16]*62+[15]*57).tolist()
        shuffled=rng.permutation(len(groups))
        # Local node/length bucketing limits padding in all arms. Random
        # order within successive pools prevents deterministic co-membership.
        by=sorted(shuffled,key=lambda i:(ns[i]//3,lens[i]//48))
        layout=np.concatenate([rng.permutation(by[k:k+128]) for k in range(0,len(by),128)])
        ends=np.cumsum(sizes)
        batches=[x.tolist() for x in np.split(layout,ends[:-1])]
        base_order=[]
        order_pool=defaultdict(list)
        for j,b in enumerate(batches):
            order_pool[len(b)].append(j)
        for ids in order_pool.values():
            rng.shuffle(ids)
        taken=Counter()
        for k in sizes:
            base_order.append(order_pool[k][taken[k]])
            taken[k]+=1
        lengths=[float(lens[b].mean()) for b in batches]
        keys=[(len(b),int(ns[b].mean())//3,int(lens[b].mean())//48) for b in batches]
        scores=[float(difficulty[b].mean()) for b in batches]
        length=controlled_order(base_order,[len(b) for b in batches],lengths,epoch) if epoch<2 else base_order.copy()
        eos=controlled_order(base_order,keys,scores,epoch) if epoch<2 else base_order.copy()
        order=dict(S0=base_order,S1=length,S2=eos)
        assert [keys[i] for i in eos]==[keys[i] for i in base_order]
        summary={}
        for a,seq in order.items():
            assert sorted(seq)==list(range(119))
            assert [len(batches[k]) for k in seq]==sizes
            all_idx=[i for k in seq for i in batches[k]]
            first=[i for k in seq[:29] for i in batches[k]]
            assert len(set(all_idx))==len(groups)
            summary[a]=dict(first_quartile_mean_score=float(difficulty[first].mean()),
                            first_quartile_mean_length=float(lens[first].mean()),
                            first_quartile_mean_nodes=float(ns[first].mean()),
                            true_tokens=int(lens[all_idx].sum()),
                            padding_tokens=int(sum(lens[b].max()*len(b) for b in batches)))
        assert len({(v["true_tokens"],v["padding_tokens"]) for v in summary.values()})==1
        out.append(dict(epoch=epoch+1,batches=[[str(groups[i]) for i in b] for b in batches],order=order,receipt=summary))
    return out


def main():
    table={r["group"]:r for r in jsonl(EXP/"P21_condition_curriculum/data/graph_features.jsonl")}
    train=rows(P27/"data_manifest/A_train.csv")
    val=rows(P27/"data_manifest/A_val.csv")
    assert len(train)==1847 and len(val)==VALIDATION
    n=len(train)
    data=train+val
    extra=[table[r["Group_ID"]] for r in data]
    assert all(len(x["SLICES"].split())==t["length"] for x,t in zip(data,extra))
    assert all(x["Group_ID"]==t["group"] for x,t in zip(data,extra))
    groups=np.array([r["Group_ID"] for r in data])
    assert len(groups)==len(set(groups))
    full=np.arange(n)
    y=np.empty((len(data),len(SEEDS)))
    for j,s in enumerate(SEEDS):
        label=read(P22/f"data/eos_groups_seed{s}.json")
        if isinstance(label,dict):
            label=label["groups"]
        by={r["group"]:float(r["eos_nll"]) for r in label}
        y[:,j]=[by[g] for g in groups]
    cfg=read(P22/"configs/design.json")["eos"]
    alphas=cfg["alphas"]
    splitter=GroupKFold(5)
    pred=np.full_like(y,np.nan)
    info=[]
    fnum={}
    for fold,(tr,hold) in enumerate([*splitter.split(full,groups=groups[:n]),
                                     (full,np.arange(n,len(data)))]):
        cv=[np.zeros((len(alphas),3)),0]
        for fit,check in splitter.split(tr,groups=groups[tr]):
            fit,check=tr[fit],tr[check]
            assert not set(groups[fit]) & set(groups[check])
            xx=features(extra,fit)[0]["E3"]
            for k,a in enumerate(alphas):
                rw=make_pipeline(StandardScaler(),Ridge(alpha=a))
                rw.fit(xx[fit],y[fit])
                cv[0][k]+=abs(rw.predict(xx[check])-y[check]).sum(axis=0)
            cv[1]+=len(check)
        alpha=np.array(alphas)[np.argmin(cv[0]/cv[1],axis=0)]
        assert not set(groups[tr]) & set(groups[hold])
        xx=features(extra,tr)[0]["E3"]
        for j,a in enumerate(alpha):
            model=make_pipeline(StandardScaler(),Ridge(alpha=float(a)))
            model.fit(xx[tr],y[tr,j])
            pred[hold,j]=model.predict(xx[hold])
        fnum.update({str(groups[i]):fold for i in hold})
        info.append(dict(fold=fold,train_n=len(tr),held_n=len(hold),best_alphas=alpha.tolist(),
                         held_groups=groups[hold].tolist(),fit_groups=groups[tr].tolist()))
    assert np.isfinite(pred).all()
    out=[]
    schedules={}
    for j,s in enumerate(SEEDS):
        low,hi=np.quantile(pred[:n,j],[1/3,2/3])
        def label(v):
            return "easy" if v<=low else "medium" if v<=hi else "hard"
        schedules[str(s)]=build_schedule([{**row,"n_atoms":table[row["Group_ID"]]["n_atoms"]}
                                          for row in train],pred[:n,j],s)
        for k,r in enumerate(data):
            group=r["Group_ID"]
            out.append(dict(seed=s,group=group,split="train_oof" if k<n else "val",
                fold=fnum[group],n_nodes=table[group]["n_atoms"],targets=len(r["SLICES"].split())+1,
                score=pred[k,j],teacher_eos=y[k,j],difficulty=label(pred[k,j]),
                threshold_low=low,threshold_high=hi))
    csv_out(ROSTER/"eos_difficulty_oof.csv",out)
    dump(ROSTER/"batch_manifest.json",schedules)
    cross=[dict(seeds=[SEEDS[i],SEEDS[j]],spearman=float(spearmanr(pred[:n,i],pred[:n,j]).statistic))
           for i,j in ((0,1),(0,2),(1,2))]
    dump(ROSTER/"difficulty_receipt.json",dict(passed=True,train_groups=n,validation_groups=VALIDATION,
         protocol="P22 E3 strict nested outer group OOF, train-only spline cutpoints & scaling, train tertiles",
         label_source="frozen P22 joint-task M1 true terminal EOS NLL, applied as a training order proxy in single formation-energy M1",
         folds=info,ranking=cross,source_sha={k:digest(p) for k,p in {
             "graph_features":EXP/"P21_condition_curriculum/data/graph_features.jsonl",
             "teacher42":P22/"data/eos_groups_seed42.json","teacher43":P22/"data/eos_groups_seed43.json",
             "teacher44":P22/"data/eos_groups_seed44.json","train":P27/"data_manifest/A_train.csv",
             "val":P27/"data_manifest/A_val.csv"}.items()}))
    print("B CPU OOF / batch PASS",n,VALIDATION,cross,flush=True)

if __name__=="__main__":
    main()
