"""Exploratory same-group association between locality and teacher-forced accuracy."""
from collections import defaultdict
import numpy as np
from scipy.stats import rankdata
from p66 import *

def scores(rec):
    bank={}
    for r in rec:
        q=bank.setdefault(r['group'],defaultdict(float))
        for k in ('nll','tokens','edge_hit','edge_n','U_hit','U_n','V_hit','V_n'):
            q[k]+=r.get(k,0)
    return bank

def residual(z,x):
    return EMAIL_REDACTED(x,z,rcond=None)[0]

def corr_boot(a,b,n=4000):
    if np.std(a)==0 or np.std(b)==0:return None,None
    rng=np.random.default_rng(sid('mechanism association CI',len(a)))
    rs=rng.integers(len(a),size=(n,len(a)))
    xl=a[rs];yl=b[rs]
    xl-=xl.mean(1)[:,None]; yl-=yl.mean(1)[:,None]
    z=np.sum(xl*yl,axis=1)/np.sqrt(np.sum(xl*xl,axis=1)*np.sum(yl*yl,axis=1))
    return float(np.corrcoef(a,b)[0,1]),np.quantile(z[np.isfinite(z)],[.025,.975]).tolist()

def main():
    p=rows('metrics/locality_TLS_BFS_paired.csv')
    v={r['group']:r for r in rows('metrics/locality_per_structure.csv') if r['split']=='val' and r['arm']=='A2'}
    s=[];measure=[]
    for sd in SEEDS:
        a,b=[scores(read(f'checkpoints/{sd}/{arm}/step_2000/validation_common_A0_A1.json')) for arm in ('A3','A2')]
        keep=[]
        for r in p:
            k=r['group']
            if r['BFS']=='':continue
            x,y=a[k],b[k]
            assert all(x[c]==y[c] for c in ('tokens','edge_n','U_n','V_n'))
            gain=float(r['BFS'])-float(r['TLS'])
            w=dict(seed=sd,group=k,locality_gain=gain,nodes=int(v[k]['nodes']),edges=int(v[k]['edges']),
                   NLL_gain=(y['nll']-x['nll'])/x['tokens'],
                   **{j+'_accuracy_gain':(x[j+'_hit']-y[j+'_hit'])/x[j+'_n'] for j in ('U','V','edge')})
            keep.append(w);measure.append(w)
        cx=np.array([[1,x['nodes'],x['edges']] for x in keep])
        u=rankdata([x['locality_gain'] for x in keep])
        for k in ('NLL_gain','U_accuracy_gain','V_accuracy_gain','edge_accuracy_gain'):
            w=rankdata([x[k] for x in keep])
            r,band=corr_boot(u,w)
            j,l=corr_boot(residual(u,cx),residual(w,cx))
            s.append(dict(seed=sd,mechanism=k,n=len(keep),spearman=r,group_95=band,
                     rank_residual_nodes_edges=j,rank_residual_group_95=l))
    table('metrics/mechanism_pairs.csv',measure)
    table('metrics/mechanism_association.csv',s)
    print('Archived validation mechanism analysis complete',len(measure))

if __name__=='__main__':main()
