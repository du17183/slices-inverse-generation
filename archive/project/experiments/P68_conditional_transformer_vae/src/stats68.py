"""Request-group paired statistics and latent mechanism readout."""
from collections import defaultdict
from itertools import combinations
import numpy as np
from scipy.spatial.distance import cdist, pdist
from p68 import *
from geometry38 import metric
from analyze62 import geom_metrics


def interval(x):
    vals=np.asarray(x,dtype=float)
    vals=vals[np.isfinite(vals)]
    return np.quantile(vals,[.025,.975]).tolist() if len(vals) else None


def quant(x):
    return np.quantile(x,[0,.1,.25,.5,.75,.9,1]).tolist() if len(x) else []


def bootstrap(seed,rows_,n=4000):
    groups=list(dict.fromkeys(r['group'] for r in rows_))
    ix=np.asarray([groups.index(r['group']) for r in rows_])
    if len(groups)<2:return np.ones((1,len(groups)),dtype=int),ix
    rng=np.random.default_rng(seed)
    w=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=n)
    return np.vstack((np.ones(len(groups),dtype=int),w)),ix


def classes(rows_,w,ix):
    available=w[:,ix]>0
    seen=np.zeros_like(available)
    later=[[] for _ in rows_]
    for i,r in enumerate(rows_):
        for j in r['assoc']:
            later[j].append(i)
    n={k:np.zeros(len(w),dtype=int) for k in ('strict','expanded','old','joint')}
    hit=np.array([x['hit'] for x in rows_])
    for i,r in enumerate(rows_):
        if not r['novel']:continue
        ids=[i,*later[i]]
        current=available[:,i].copy()
        seen[:,i]=current
        for k in ('strict','expanded','old'):
            if r['novel'][k]: n[k]+=current
        if r['novel']['strict']:
            n['joint']+=(available[:,ids] & hit[ids] & current[:,None]).any(1)
        available[:,ids]&=~current[:,None]
    n['unique']=seen.sum(1)
    for k in ('reasonable','parse_ok','full_reconstruction','syntax_valid','c2_replay_pass'):
        n[k]=(w[:,ix]*np.array([x['flags'][k] for x in rows_])).sum(1)
    n['hit']=(w[:,ix]*hit).sum(1)
    n['requests']=w[:,ix].sum(1)
    return n,seen


def rates(n):
    return {k:v/n['requests'] for k,v in n.items() if k!='requests'}


def prepare_distance(rows_,masks):
    ids=[i for i,r in enumerate(rows_) if r['geometry'] is not None and masks[:,i].any()]
    if len(ids)<2:
        return ids,np.zeros((len(ids),len(ids))),masks[:,ids]
    d,_=metric([rows_[i]['geometry'] for i in ids])
    np.fill_diagonal(d,0)
    return ids,d,masks[:,ids]


def row_means(d,m):
    n=m.sum(1)
    f=m.astype(np.float64)
    r=np.full(len(n),np.nan)
    yes=n>=2
    r[yes]=((f[yes]@d)*f[yes]).sum(1)/(n[yes]*(n[yes]-1))
    return r


def equal_global(left,right,rng,reps=32):
    pre=[[r['geometry'] for i,r in enumerate(rows_) if mask[i] and r['geometry'] is not None]
         for rows_,mask in (left,right)]
    k=min(map(len,pre))
    if k<2:return dict(n_each=k,left={},right={})
    out=[]
    for p in pre:
        vals=defaultdict(list)
        for _ in range(1 if len(p)==k else reps):
            d=geom_metrics([p[i] for i in rng.choice(len(p),k,replace=False)])
            for name,val in d.items():
                if val is not None:vals[name].append(val)
        out.append({a:float(np.mean(v)) for a,v in vals.items()})
    return dict(n_each=k,left=out[0],right=out[1])


def strata(lr,lm,rr,rm):
    def panel(rows_,masks):
        choices=defaultdict(list)
        for i,r in enumerate(rows_):
            if r['geometry'] is not None and masks[:,i].any():
                choices[(r['target'],r['system'],r['formula'])].append(i)
        d={}
        for key,ids in choices.items():
            if len(ids)<2:continue
            a=masks[:,ids]
            x,_=metric([rows_[i]['geometry'] for i in ids])
            np.fill_diagonal(x,0)
            d[key]=(row_means(x,a),a.sum(1))
        return d
    lp,rp=panel(lr,lm),panel(rr,rm)
    names=sorted(lp.keys()&rp.keys())
    if not names:
        return dict(strata=[],count=0,n_each=0,left=None,right=None,ci95=None,centered95=None,valid_bootstraps=0)
    left=np.stack([lp[k][0] for k in names],1)
    right=np.stack([rp[k][0] for k in names],1)
    k=np.minimum(np.stack([lp[z][1] for z in names],1),np.stack([rp[z][1] for z in names],1))
    include=k>=2
    keep=k*include
    numeric=dict(count=int(include[0].sum()),n_each=int(keep[0].sum()))
    listed=[dict(target=z[0],system=z[1],formula=z[2],n_left=int(lp[z][1][0]),n_right=int(rp[z][1][0]),
                 n_each=int(k[0,j]),left=float(left[0,j]),right=float(right[0,j]))
            for j,z in enumerate(names) if include[0,j]]
    ngrp=include.sum(1)
    nall=keep.sum(1)
    den=np.maximum(ngrp,1)
    lm=np.where(include,left,0).sum(1)/den
    rm=np.where(include,right,0).sum(1)/den
    val=(lm-rm)[1:][(ngrp[1:]>=5)&(nall[1:]>=20)]
    point=(lm-rm)[0] if ngrp[0] else None
    relative=float(lm[0]/rm[0]-1) if ngrp[0] and rm[0]>0 else None
    centered=val-val.mean()+point if len(val) and point is not None else []
    return dict(**numeric,strata=listed,left=float(lm[0]) if ngrp[0] else None,
                right=float(rm[0]) if ngrp[0] else None,relative=relative,delta=point,
                ci95=interval(val),centered95=interval(centered),valid_bootstraps=len(val))


def compare(a,b,dec,objects):
    l,r=(objects[(key,dec)] for key in (a,b))
    assert len(l['rows'])==len(r['rows'])
    assert [x['id'] for x in l['rows']]==[x['id'] for x in r['rows']]
    out={}
    for key in ('strict','expanded','joint','unique','reasonable','full_reconstruction','hit','parse_ok'):
        value=100*(l['rates'][key]-r['rates'][key])
        err=value[1:]
        out[key]=dict(delta=float(value[0]),ci95=interval(err),
                      centered95=interval(err-err.mean()+value[0]) if len(err) else None)
    glob=equal_global((l['rows'],l['reps'][0]),(r['rows'],r['reps'][0]),
                      np.random.default_rng(sid('point-geometry',a,b,dec)))
    # Sampling each catalogue down to the smaller number has the pairwise mean
    # in expectation, so integrating the equal-size subsampling is exact.
    vals=[x['global_means'] for x in (l,r)]
    v=(vals[0]-vals[1])[1:]
    pt=vals[0][0]-vals[1][0]
    out['geometry']=glob|dict(delta=float(pt) if np.isfinite(pt) else None,ci95=interval(v),
                            centered95=interval(v-np.nanmean(v)+pt) if np.isfinite(v).any() else None)
    if dec=='C2':
        out['conditioned']=strata(l['rows'],l['reps'],r['rows'],r['reps'])
    return out


def make_summary(cell,counts,reps):
    tape=cell['rows']
    unique=[r for i,r in enumerate(tape) if reps[0,i]]
    valid=[r for r in tape if r['proxy'] is not None]
    timed=cell['timing']
    loss=[abs(r['proxy']-r['target']) for r in valid]
    types=Counter(r['formula'] for r in unique)
    props=defaultdict(list)
    for r in valid:props[r['formula']].append((r['proxy'],r['target']))
    z={k:int(v[0]) for k,v in counts.items()}
    geom=geom_metrics([r['geometry'] for r in unique if r['geometry'] is not None])
    served=cell['last_mtime']-cell['first_mtime'] if cell['first_mtime'] and cell['last_mtime'] else None
    d=dict(arm=cell['cell']['arm'],decoder=cell['cell']['decoder'],**z,
        complete_input=len(timed)>0 and sum(x['requests'] for x in timed)==len(tape),
        geometry=geom,formula_count=len(types),formulas=types,
        electronic_proxy_mae=float(np.mean(loss)) if loss else None,
        proxy_n=len(loss),proxy_quantiles=quant([r['proxy'] for r in valid]),
        proxy_formula={k:dict(n=len(v),mae=float(np.mean([abs(a-b) for a,b in v])),
                             hits=sum(abs(a-b)<=WIDTH for a,b in v)) for k,v in props.items()},
        graph_known=sum(x['graph_rep'] is not None for x in tape),
        graph_count=len({x['graph_rep'] for x in tape if x['graph_rep'] is not None}),
        graph_unknown=sum(x['graph_unknown'] for x in tape),
        s3_errors=sum('matcher_error' in r for r in tape),
        geometry_failed=sum('geometry_error' in r for r in tape),
        gpu_wall_s=sum(x['wall_complete_s'] for x in timed),eval_cpu_s=sum(r['cpu_s'] for r in tape),
        cpu_job_wall_sum_s=sum(r['worker_s'] for r in tape),match_s=cell['seconds'],
        throughput_wall_s=served,physical_forwards=sum(x['physical_steps']+1 for x in timed),
        tokens=sum(r['token_count'] for r in tape),states=cell['states'])
    return d


def main():
    plan=read('manifests/formal_execution.json')
    objects={}
    summary=[]
    for c in plan['cells']:
        a,d=c['arm'],c['decoder']
        cell=read(f'metrics/cells/{a}_{d}.json')
        rr=cell['rows']
        w,ix=bootstrap(sid('paired-resample',d,len(rr)),rr)
        counts,reps=classes(rr,w,ix)
        _,dist,mask=prepare_distance(rr,reps)
        obj=dict(rows=rr,reps=reps,rates=rates(counts),global_means=row_means(dist,mask))
        dsc=make_summary(cell,counts,reps)
        summary.append(dsc)
        objects[(a,d)]=obj
    comparisons={}
    for dec in ('C2','C0'):
        for r in (*ARMS,'W3'):
            if r=='A3' or (r,dec) not in objects:continue
            comparisons[f'A3−{r}:{dec}']=compare('A3',r,dec,objects)
        if ('EQ3',dec) in objects:
            for r in ('EQ1','EQ2'):
                if (r,dec) in objects:
                    comparisons[f'EQ3−{r}:{dec}']=compare('EQ3',r,dec,objects)
    write('metrics/statistics.json',dict(summary=summary,comparisons=comparisons,bootstrap_B=4000,
                                         bootstrap_unit='actual twenty-request batch seed (paired)'))
    print('P68 statistics complete',len(summary),flush=True)

if __name__=='__main__':main()
