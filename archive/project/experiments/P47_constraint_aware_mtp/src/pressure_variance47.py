"""Descriptive held-out association checks; these never set training weights."""
import numpy as np
from diagnose47 import joint
from study47 import DATA, PHASES, WINDOW, dump, key


def features(a,split):
    with np.load(DATA/f"{split}_causal_difficulty.npz",allow_pickle=False) as f:
        e=f["entropy"]
    idx,j=np.nonzero(a["state"][:,:,11]==1)
    phase=a["state"][idx,j,0]
    n=a["length"][idx]
    with np.load(DATA/f"{split}_weight_manifest.npz",allow_pickle=False) as f:
        rank=f["u"][idx,j]
    return dict(group=idx,phase=phase,positions=j/WINDOW,length=n/WINDOW,
                to_eos=(n-j-1)/WINDOW,entropy=e[idx,j],observed_nll=a["ref_nll"][idx,j],
                y=a["r"][idx,j],rank=rank)


def design(a,columns):
    p=np.eye(len(PHASES),dtype=float)[a["phase"]]
    out=[p]
    for n in columns:
        x=a[n].astype(float)
        out.extend([x[:,None],(x*x)[:,None]])
    return np.column_stack(out)


def main():
    train=features(joint("A_train"),"A_train")
    val=features(joint("A_val"),"A_val")
    rng=np.random.default_rng(key("pressure variance group intervals"))
    n=int(val["group"].max())+1
    bs=rng.multinomial(n,np.full(n,1/n),size=4000)
    gid=val["group"]
    pack=lambda score: np.bincount(gid,weights=score,minlength=n)
    dn=np.bincount(gid,minlength=n)
    metrics={}
    for metric in ("y","rank"):
        y=val[metric].astype(float)
        dy,ds=pack(y),pack(y*y)
        denominator=bs@ds-(bs@dy)**2/(bs@dn)
        stats={}
        for label,cols in (
            ("phase",()),("phase_position_length",("positions","length")),
            ("plus_causal_entropy",("positions","length","entropy")),
            ("plus_oracle_true_next_nll_diagnostic_only",("positions","length","entropy","observed_nll","to_eos"))):
            a,b=design(train,cols),design(val,cols)
            w=np.linalg.lstsq(a,train[metric],rcond=None)[0]
            error=(y-b@w)**2
            r2=1-error.sum()/np.sum((y-y.mean())**2)
            bo=1-(bs@pack(error))/denominator
            stats[label]=dict(R2=float(r2),group_bootstrap_ci=np.quantile(bo,[.025,.975]).tolist())
        metrics["raw_pressure" if metric=="y" else "frozen_rank"]=stats
    dump(DATA/"diagnostic_heldout_variance.json",dict(fixed_regressor="stage one-hot and named feature quadratics",
        validation_groups=n,tag="descriptive, not used in weighting",results=metrics))



if __name__=="__main__":
    main()
