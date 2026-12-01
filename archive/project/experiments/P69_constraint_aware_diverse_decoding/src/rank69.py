"""Slot-constrained quality and diversity selectors with exact PSD diagnostics."""
from collections import defaultdict
import time
import numpy as np
from geometry38 import metric
from p69 import *

METHODS=('R0','R1','R2','R3','R4')
ELIGIBLE=('reasonable','c2_replay_pass','parse_ok','full_reconstruction')


class CandidateBank:
    def __init__(self,rows_,n,tag):
        self.rows=rows_
        self.n=n
        self.groups={}
        self.tag=tag
        ordered=defaultdict(list)
        fail=Counter()
        for r in rows_:
            must=all(r['flags'][k] for k in ELIGIBLE)
            if not must:
                fail['evaluation_rejected']+=1
            elif not (r.get('geometry') and r.get('novel') and np.isfinite(r.get('generated_log_probability',np.nan))):
                fail['missing_selection_evidence']+=1
            else:
                ordered[(r['target'],r['system'])].append(r['i'])
        self.excluded=fail
        for key,ix in ordered.items():
            selected=[rows_[i] for i in ix]
            fw=defaultdict(list)
            for j,r in enumerate(selected):fw[r['slot']].append(j)
            slots=sorted(fw)
            assert all(1<=len(w)<=4 for w in fw.values())
            D,_=metric([r['geometry'] for r in selected])
            np.fill_diagonal(D,0.)
            quality=np.array([r['generated_log_probability'] for r in selected])
            spread=float(np.ptp(quality))
            norm=(quality-quality.min())/spread if spread else np.zeros_like(quality)
            order={int(i):sid('uniform-rank',self.tag,selected[i]['id']) for i in range(len(ix))}
            self.groups[key]=dict(ids=np.array(ix),slots=slots,options={k:np.array(v) for k,v in fw.items()},
                                  D=D,quality=quality,norm=norm,order=order,dpp={})

    def kernel(self,gamma,save=False):
        report=[]
        for key,g in self.groups.items():
            if gamma not in g['dpp']:
                q=1.+g['norm']
                C=np.exp(-gamma*(g['D']+g['D'].T)*.5)
                L=q[:,None]*C*q[None,:]
                eigen=np.linalg.eigvalsh(L)
                tolerance=1e-10*max(1.,float(eigen[-1]))
                if eigen[0]<-tolerance:
                    raise ValueError(f'Non-PSD kernel for {key}: {eigen[0]} < {-tolerance}')
                condition=float(eigen[-1]/eigen[0]) if eigen[0]>tolerance else None
                g['dpp'][gamma]=(L,eigen,tolerance,condition)
            L,eigen,tol,cond=g['dpp'][gamma]
            report.append(dict(tag=self.tag,condition=key,gamma=gamma,dimension=len(L),lo=float(eigen[0]),
                               hi=float(eigen[-1]),PSD_tolerance=tol,condition_number=cond,
                               numeric_rank=int((eigen>tol).sum()),ill_conditioned=cond is None or cond>=1e12))
            if save:
                des=H/f'reranking/{self.tag}_kernel_{key[1]}_{gamma:.2f}.npz'
                np.savez_compressed(des,L=L,ids=g['ids'],eigenvalues=eigen)
        return report

    def choose(self,method,slots=None,lam=.5,gamma=1.,evidence=False):
        v=np.full(self.n,-1,dtype=np.int32)
        log=[]
        for key,g in self.groups.items():
            q=g['quality']; qp=g['norm'];D=g['D']
            nearest=np.ones(len(q))
            chosen=[]
            if method=='R3':
                L,_,tol,cond=g['dpp'][gamma]
                res=L.diagonal().copy()
                factor=np.zeros((len(g['slots']),len(q)))
                depth=0
            for s in g['slots']:
                if slots is not None and not slots[s]:continue
                op=g['options'][s]
                rank_depleted=False
                if method=='R0':
                    value=np.array([-g['order'][i] for i in op],dtype=np.int64)
                elif method=='R1' or (method in ('R2','R4') and not chosen):
                    value=q[op]
                elif method=='R2':
                    value=lam*qp[op]-(1-lam)*(1-nearest[op])
                elif method=='R3':
                    value=res[op]
                    if max(value)<=tol:
                        rank_depleted=True
                        value=q[op]
                elif method=='R4':
                    value=nearest[op]
                else:raise ValueError(method)
                j=max(range(len(op)),key=lambda i:(value[i],q[op[i]],-int(g['ids'][op[i]])))
                ind=op[j]; idx=int(g['ids'][ind])
                if method in ('R2','R4'):
                    np.minimum(nearest,D[ind],out=nearest)
                if method=='R3' and not rank_depleted:
                    with np.errstate(invalid='raise',divide='raise'):
                        row=(L[ind]-factor[:depth,ind]@factor[:depth])/np.sqrt(res[ind])
                    factor[depth]=row; depth+=1
                    res-=row**2
                    if res.min() < -10*tol:
                        raise ValueError(f'DPP unstable pivot {key}/{s}, residual min {res.min()}')
                if evidence:
                    log.append(dict(slot=s,target_group=key,method=method,chosen=idx,eligible=g['ids'][op].tolist(),
                         scores=value.tolist(),rank_depleted=rank_depleted,
                         history=[int(g['ids'][k]) for k in chosen],previous_selected=len(chosen)))
                chosen.append(ind)
                assert v[s]<0
                v[s]=idx
        return v,log
