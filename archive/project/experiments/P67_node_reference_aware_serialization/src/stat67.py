"""Predictable group bootstrap for mean, pooled percentile and threshold changes."""
from collections import defaultdict
from pathlib import Path
from time import monotonic,sleep
import numpy as np
from p67 import *

REPS=4000
BOOT=67001

def quant(counts,q):
    z=np.cumsum(counts,axis=-1)
    n=z[:,-1]
    arg=q*(n-1)
    lo=np.floor(arg);a=arg-lo
    lo_val=np.argmax(z>lo[:,None],axis=1)
    hi_val=np.argmax(z>np.ceil(arg)[:,None],axis=1)
    return lo_val+(hi_val-lo_val)*a

def bands(x):
    return np.percentile(x,[2.5,97.5]).tolist()

def source_hist(g,role):
    h=np.zeros(416,dtype=np.int32)
    q=g['offsets']['distances']
    for k in ('U','V') if role=='all' else (role,):
        np.add.at(h,q[k],1)
    return h

def analyze(certs,split,summary,cmp):
    rng=np.random.default_rng(BOOT+list(COUNTS).index(split))
    n=len(certs)
    wt=rng.multinomial(n,np.full(n,1/n),size=REPS).astype(np.int32)
    mats={}
    for k in METHODS:
        configs=[g['views'][k] for g in certs]
        if any(x['errors'] for x in configs):
            raise ValueError(f'Failed certificate in {split}, {k}; see per-group evidence')
        for role in ('all','U','V'):
            D=np.vstack([source_hist(g,role) for g in configs])
            hist=D.sum(0)[None,:]
            boot_h=wt@D
            ma=np.asarray([r['offsets'][role]['mean'] for r in configs],float)
            reg=np.asarray([r['offsets'][role]['p95'] for r in configs],float)
            es=[r['offsets']['event'] for r in configs if r['offsets']['event']['n']]
            ep={k:float(np.mean([v[f] for v in es])) for k,f in [('event_j','mean'),('event_p95','p95'),('event_bandwidth','maximum')]}
            s=dict(split=split,method=k,role=role,n_groups=n,n_refs=int(hist.sum()),
                   mean=float(ma.mean()),pooled_mean=float((EMAIL_REDACTED(hist.shape[-1]))[0]/hist.sum()),
                   median=float(quant(hist,.5)[0]),p90=float(quant(hist,.9)[0]),p95=float(quant(hist,.95)[0]),
                   mean_structure_p95=float(reg.mean()),maximum=int(np.flatnonzero(hist[0])[-1]),
                   sort_s=sum(r['sort_s'] for r in configs),encode_s=sum(r['encode_s'] for r in configs),
                   event_groups=len(es),**ep)
            vectors=dict(mean=wt@ma/n,p95=quant(boot_h,.95),mean_structure_p95=wt@reg/n)
            for threshold in (128,256,384):
                s[f'p{threshold}_pp']=100*float(hist[:,threshold:].sum()/hist.sum())
                vectors[f'p{threshold}_pp']=100*boot_h[:,threshold:].sum(1)/boot_h.sum(1)
            summary.append(s)
            mats[k,role]=(s,vectors)
    pairs=[(k,'B0') for k in METHODS if k!='B0'] + [('B5',k) for k in ('B1','B2','B3','B4','Random','Spectral')]
    for a,b in pairs:
        for role in ('all','U','V'):
            pa,va=mats[a,role]
            pb,vb=mats[b,role]
            z=dict(split=split,role=role,method=a,baseline=b,n_groups=n,
                   relative_mean_decrease=1-pa['mean']/pb['mean'],event_j_change=pa['event_j']-pb['event_j'],
                   event_j_relative_change=pa['event_j']/pb['event_j']-1)
            for key in ('mean','p95','mean_structure_p95','p128_pp','p256_pp','p384_pp'):
                d=va[key]-vb[key]
                z[key+'_delta']=pa[key]-pb[key]
                z[key+'_ci95']=bands(d)
            cmp.append(z)

def main():
    cpu()
    stop=monotonic()+1200
    while not (H/'metrics/cpu_certificate_receipt.json').exists():
        if monotonic()>stop:raise TimeoutError('CPU certificates unavailable')
        sleep(1)
    summary=[];cmp=[];ct={}
    for split,n in COUNTS.items():
        groups=read(f'graph_mapping/{split}_certificates.json')
        assert len(groups)==n
        ct[split]={m:sum(not g['views'][m]['errors'] for g in groups) for m in METHODS}
        n_equal=sum(g['views']['B3']['ref_sum']==g['views']['B5']['ref_sum']==g['ref_cost_lower_numerator'] for g in groups)
        assert n_equal==n
        analyze(groups,split,summary,cmp)
        print('P67 paired bootstrap',split,n,flush=True)
    lookup={(x['split'],x['role'],x['method']):x for x in summary}
    base=min(('B3','B4'),key=lambda k:(lookup['val','all',k]['mean'],k))
    c=next(v for v in cmp if (v['split'],v['role'],v['method'],v['baseline'])==('val','all','B5',base))
    gate=dict(graph_parser_C2=all(all(i==COUNTS[k] for i in cc.values()) for k,cc in ct.items()),
              mean_10_pct=c['relative_mean_decrease']>=.10 and c['mean_ci95'][1]<0.,
              p95=c['p95_delta']<=-1. and c['p95_ci95'][1]<0.,
              long128=c['p128_pp_delta']<=-.5 and c['p128_pp_ci95'][1]<0.,
              event_guard=c['event_j_relative_change']<=.05)
    table('metrics/algorithm_aggregate.csv',summary)
    table('metrics/paired_intervals.csv',cmp)
    write('metrics/experimental_results.json',dict(rows=summary,paired=cmp,certificates=ct,
         stronger_simple=base,cpu_pre_cif_gate=gate,exact_equal_n=sum(COUNTS.values()),bootstrap_reps=REPS,
         bootstrap_seed=BOOT,primary=c))
    print('Frozen CPU gate',gate,base,flush=True)

if __name__=='__main__':main()
