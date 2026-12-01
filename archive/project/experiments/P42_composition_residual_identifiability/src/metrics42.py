"""Composition-clustered confidence intervals and within-composition rank metrics."""
from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy.stats import rankdata

from common42 import finite,SEED


def interval(v):
    v=np.asarray(v)
    v=v[np.isfinite(v)]
    return np.quantile(v,[.025,.975]).tolist() if len(v) else None


class GroupResampling:
    def __init__(self, group, count=10000, seed=SEED):
        self.labels,self.codes=np.unique(group,return_inverse=True)
        n=len(self.labels)
        self.draws=np.random.default_rng(seed).multinomial(n,np.full(n,1./n),size=count).astype(np.float32)
        self.n_rows=len(group)
        self.group_sizes=self.reduce(np.ones(len(group)))
        self.denominator=self.draws @ self.group_sizes

    def reduce(self,a):
        return np.bincount(self.codes,weights=a,minlength=len(self.labels))

    def weighted_mean(self,x):
        sample=EMAIL_REDACTED(x)/self.denominator
        return dict(point=float(np.mean(x)),ci=interval(sample))

    def ordered_groups(self, a):
        perm=np.argsort(a,kind="stable")
        order=a[perm]
        split=np.flatnonzero(np.r_[True,order[1:]!=order[:-1]])
        sizes=np.diff(np.r_[split,len(a)])
        begins=np.repeat(split,sizes)
        after=np.repeat(split+sizes,sizes)
        return perm,begins,after

    def weighted_ranks(self, w, ordering):
        perm,left,right=ordering
        c=np.column_stack([np.zeros(len(w)),np.cumsum(w[:,perm],axis=1,dtype=np.float64)])
        ranks=np.empty_like(w,dtype=float)
        ranks[:,perm]=(c[:,right]+c[:,left])/2
        return ranks

    def weighted_corr(self, a,b,w):
        n=w.sum(1)
        avg=(a*w).sum(1)/n
        bvg=(b*w).sum(1)/n
        ca=a-avg[:,None]
        cb=b-bvg[:,None]
        den=np.sqrt((w*ca**2).sum(1)*(w*cb**2).sum(1))
        xy=(w*ca*cb).sum(1)
        return np.divide(xy,den,out=np.full_like(den,np.nan,dtype=float),where=den>1e-15)

    def metrics(self,y,p):
        y=np.asarray(y,float)
        p=np.asarray(p,float)
        mae=self.weighted_mean(np.abs(y-p))
        se=(y-p)**2
        sums=np.column_stack([self.reduce(a) for a in (se,y,y*y,p,p*p,y*p)])
        with np.errstate(divide="ignore",invalid="ignore"):
            den=self.denominator
            mse,ey,yy,ep,pp,yp=(self.draws@sums/den[:,None]).T
            var_y=np.maximum(0,yy-ey*ey)
            var_p=np.maximum(0,pp-ep*ep)
            c=np.sqrt(var_y*var_p)
            r=np.divide(yp-ey*ep,c,out=np.full_like(c,np.nan),where=c>1e-12)
            r2=1-np.divide(mse,var_y,out=np.full_like(mse,np.nan),where=var_y>1e-15)
        y0=self.ordered_groups(y)
        p0=self.ordered_groups(p)
        spearman=[]
        if np.ptp(p)>0 and np.ptp(y)>0:
            for w in np.array_split(self.draws,40):
                w=w[:,self.codes]
                spearman.extend(self.weighted_corr(self.weighted_ranks(w,y0),self.weighted_ranks(w,p0),w))
        pearson0=self.weighted_corr(y[None,:],p[None,:],np.ones((1,len(y))))[0]
        rank0=self.weighted_corr(rankdata(y)[None,:],rankdata(p)[None,:],np.ones((1,len(y))))[0]
        return dict(rows=len(y),groups=len(self.labels),mae=mae,
                    rmse=dict(point=float(np.sqrt(se.mean())),ci=interval(np.sqrt(mse))),
                    r2=dict(point=finite(1-se.mean()/y.var()) if y.var()>1e-15 else None,ci=interval(r2)),
                    pearson=dict(point=finite(pearson0),ci=interval(r)),
                    spearman=dict(point=finite(rank0),ci=interval(spearman)))


def ranking(pairs, columns):
    out={}
    for gate in (0.,.01):
        data=[r for r in pairs if abs(r["truth_gap"])>=max(1e-14,gate)]
        if not data:
            out[str(gate)]={"pairs":0,"groups":0,"models":{}}
            continue
        groups=defaultdict(list)
        for r in data:groups[r["comp_key"]].append(r)
        g=sorted(groups)
        ordered=[r for name in g for r in groups[name]]
        yy=np.array([r["truth_gap"] for r in ordered])
        rng=np.random.default_rng(SEED)
        choices=rng.integers(len(g),size=(10000,len(g)))
        resampler=GroupResampling([r["comp_key"] for r in ordered],count=10000)
        info={}
        for name in columns:
            p=np.asarray([r[name] for r in ordered])
            score=np.where(abs(p)<=1e-14,.5,(p*yy>0).astype(float))
            mean_group=np.bincount(resampler.codes,weights=score)/resampler.group_sizes
            o=dict(direction_accuracy=dict(point=float(mean_group.mean()),ci=interval(mean_group[choices].mean(1)) if len(g)>1 else None),
                   pair_ties=int(sum(abs(p)<=1e-14)))
            if np.ptp(p)>0:
                raw=resampler.metrics(yy,p)
                o["signed_gap_spearman"]=raw["spearman"]
                o["signed_gap_mae"]=raw["mae"]
            else:
                o["signed_gap_spearman"]={"point":None,"ci":None}
                o["signed_gap_mae"]=resampler.weighted_mean(abs(yy-p))
            if len(g)<2:
                o["signed_gap_spearman"]["ci"]=None
                o["signed_gap_mae"]["ci"]=None
            info[name]=o
        out[str(gate)]={"pairs":len(data),"groups":len(g),"models":info}
    return out
