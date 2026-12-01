"""Frozen distribution of pressure weights and matched loss controls."""
import numpy as np
import torch
from torch.nn import functional as F

from data45 import aux_targets
from mtp45 import ce
from study47 import DATA, PHASES, PLAN, P46, atomic_npz, dump, key


def valid_positions(length,T):
    return np.arange(T)[None,:]<(length[:,None]-1)


def from_r(values,r,alive):
    left=np.searchsorted(values,r,"left")
    right=np.searchsorted(values,r,"right")
    rank=(left+right)/(2*values.size)
    return np.where(alive,1-PLAN["alpha"]*rank,1).astype(np.float32),rank.astype(np.float32)


def read(split):
    with np.load(DATA/f"{split}_prefix_state_and_legal.npz",allow_pickle=False) as fin:
        return {k:fin[k] for k in fin.files}


def seal():
    splits={sp:read(sp) for sp in ("A_train","A_val")}
    observations={}
    for split in splits:
        with np.load(DATA/f"{split}_observations.npz",allow_pickle=False) as f:
            observations[split]=f["r"]
    q=splits["A_train"]
    valid=valid_positions(q["length"],q["state"].shape[1])
    alive=q["state"][:,:,11]==1
    selected=valid&alive
    reference=np.sort(observations["A_train"][selected])
    assert np.isfinite(reference).all() and reference.size>0
    mapped,u=from_r(reference,observations["A_train"],alive)
    schedule=np.load(P46/"data/schedule_42.npy",allow_pickle=False)
    exposure=np.bincount(schedule.ravel(),minlength=len(q["length"]))[:,None]
    repetition=np.broadcast_to(exposure,valid.shape)
    def exposure_mean(mask):
        return np.average(mapped[mask].astype(np.float64),weights=repetition[mask])
    global_mean=exposure_mean(valid)
    means=np.array([exposure_mean(valid&(q["state"][:,:,0]==j))
                    if (valid&(q["state"][:,:,0]==j)).any() else global_mean for j in range(len(PHASES))],dtype=np.float32)
    stats={}
    for split,m in splits.items():
        validpos=valid_positions(m["length"],m["state"].shape[1])
        alive=m["state"][:,:,11]==1
        pressure=observations[split]
        raw,u=from_r(reference,pressure,alive)
        raw[~validpos]=0
        phase=m["state"][:,:,0].copy()
        normalized=raw/global_mean
        stats[split]=dict(aux_valid=int(validpos.sum()),neutral=int((validpos&~alive).sum()),
            global_normalized=dict(mean=float(normalized[validpos].mean()),std=float(normalized[validpos].std()),
                quantiles=np.quantile(normalized[validpos],[0,.01,.25,.5,.75,.99,1]).tolist()),
            by_phase={name:dict(n=int(np.sum(validpos&(phase==i))),
                  mean=float(normalized[validpos&(phase==i)].mean()) if np.any(validpos&(phase==i)) else None)
                      for i,name in enumerate(PHASES)})
        atomic_npz(DATA/f"{split}_weight_manifest.npz",raw=raw,weight=normalized.astype(np.float32),u=u,valid=validpos,phase=phase,length=m["length"],
                   group=m["group"])
    atomic_npz(DATA/"training_ecdf.npz",ranks=reference,phase_means=means,normalizer=np.array(global_mean))
    dump(DATA/"weight_summary.json",dict(status="PASS",phases=PHASES,phase_means=means.tolist(),
         rank_observations=len(reference),split=stats,normalizer=float(global_mean),
         effective_exposure_mean=float(np.average((mapped[valid]/global_mean).astype(np.float64),weights=repetition[valid])),
         static_exposure_mean=float(np.average((means[q["state"][:,:,0][valid]]/global_mean).astype(np.float64),weights=repetition[valid])),
         per_batch_guards="A4 exact same normalized weight multiset in each phase, length and causal entropy stratum"))


class WeightTable:
    def __init__(self,split="A_train"):
        with np.load(DATA/f"{split}_weight_manifest.npz",allow_pickle=False) as f:
            self.raw,self.phase,self.length=(f[k] for k in ("raw","phase","length"))
        with np.load(DATA/"training_ecdf.npz",allow_pickle=False) as f:
            self.means=f["phase_means"]
            self.scale=float(f["normalizer"])

        with np.load(DATA/f"{split}_causal_difficulty.npz",allow_pickle=False) as f:
            self.difficulty=f["bin"]

    def for_batch(self,arm,indices,T,step):
        length=self.length[indices]
        v=valid_positions(length,T)
        raw=self.raw[indices,:T]
        stage=self.phase[indices,:T]
        if arm=="A5":
            raw=np.where(v,self.means[np.maximum(stage,0)],0)
        scale=self.scale
        if not np.isfinite(scale) or not .5<=scale<=1:
            raise ValueError("invalid raw auxiliary weights")
        w=(raw/scale).astype(np.float32)
        if arm=="A4":
            ref=w.copy()
            rng=np.random.default_rng(key("A4 permutation",step))
            b=np.digitize(length,PLAN["length_bin"])
            for s in range(len(PHASES)):
                for d in range(len(PLAN["length_bin"])+1):
                    for difficulty in (0,1,2):
                        m=v&(stage==s)&(b[:,None]==d)&(self.difficulty[indices,:T]==difficulty)
                        if m.any():
                            w[m]=rng.permutation(ref[m])
                            assert np.array_equal(np.sort(w[m]),np.sort(ref[m]))
        assert np.isfinite(w).all() and np.all(w[~v]==0)
        assert w[v].min()>=.5-1e-6 and w[v].max()<=2+1e-6
        return w,stage,v


def objective(model,x,y,p,s,sw,arm,w=None):
    nxt,futures,_=model(x,p,s,aux=True)
    main=ce(nxt,y)
    future=aux_targets(y,sw)[0]
    z=futures[0]
    plain=ce(z,future)
    if w is None:
        auxiliary=plain*(.5 if arm=="A3" else 1.)
    else:
        assert not w.requires_grad
        v=future.ne(-100)
        items=F.cross_entropy(z.float().reshape(-1,z.shape[-1]),future.reshape(-1),reduction="none",ignore_index=-100)
        auxiliary=(items.reshape_as(w)*w).sum()/v.sum()
    return (main+auxiliary)/2,main,plain,auxiliary
