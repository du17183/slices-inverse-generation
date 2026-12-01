"""Rebuild greedy structure catalogues on every resampled request-group set."""
from collections import Counter
from itertools import combinations
import numpy as np
from scipy.stats import t
from p65 import *

SCOPES=('supervised','eligible','external','union')
FIELDS=('unique','novel','joint','hits','reasonable')

def catalogue(rows,w,lookup,nominal,scope,frozen=False):
    pop=w[:,lookup]>0
    nn=len(rows)
    result={k:np.zeros(len(w)) for k in ('novel','joint','unique')}
    hit=np.asarray([x['hit'] for x in rows],dtype=bool)
    reasonable=np.asarray([x['reasonable'] for x in rows],dtype=bool)
    for name,v in [('hits',hit),('reasonable',reasonable)]:
        result[name]=np.sum(w[:,lookup]*v[None,:],axis=1)
    later=[[] for _ in rows]
    if frozen:
        ind={r['id']:i for i,r in enumerate(rows)}
        for j,r in enumerate(rows):
            if r['representative'] is not None and r['representative']!=r['id']:
                later[ind[r['representative']]].append(j)
    else:
        for j,r in enumerate(rows):
            for i in r['assoc']: later[i].append(j)
    for i,r in enumerate(rows):
        if not reasonable[i]:continue
        if frozen and r['representative']!=r['id']:continue
        idx=np.asarray([i,*later[i]])
        available=pop[:,idx]
        if frozen:
            chosen=available.any(1)
            hit_class=available[:,hit[idx]].any(1)
            novel=r['novel'] is True
        else:
            chosen=available[:,0]
            hit_class=(available[:,hit[idx]]&chosen[:,None]).any(1)
            pop[:,idx]=available&~chosen[:,None]
            novel=r['ref'][scope] is None and scope not in r['ref_unknown']
        result['unique']+=chosen
        if novel:
            result['novel']+=chosen
            result['joint']+=hit_class
    return {k:v*100/nominal for k,v in result.items()}

def old_seed(panel):
    b=f'P64-DPFT-v1:bootstrap:{panel}'
    return int(digest(b)[:16],16)%(2**63)

def bounds(x,alpha=.05):
    return np.quantile(x,[alpha/2,1-alpha/2]).tolist()

def summarize(d,v,raw):
    shift=v-v.mean()+d
    return dict(delta=float(d),raw95=bounds(v),centered95=bounds(shift),centered975=bounds(shift,.025),
                fixed_catalogue95=bounds(raw-raw.mean()+d),raw_bias=float(v.mean()-d))

def main():
    cpu()
    out={}; memo={}; tables=[]; rows_count=Counter(); symbol_ref={k:set() for k in SCOPES}
    for x in rows('reference_library/reference_manifest.csv'):
        if x['collection']=='supervised': 
            symbol_ref['supervised'].add(x['formula'])
            if x['eligible']=='True': symbol_ref['eligible'].add(x['formula'])
        else: symbol_ref['external'].add(x['formula'])
        symbol_ref['union'].add(x['formula'])
    for s in SEEDS:
        panel=f'formal_{s}'
        lock=read(P64/f'manifests/requests/{panel}.json')
        gs={x:i for i,x in enumerate(sorted({k['crystal_group'] for k in lock}))}
        lookup=np.array([gs[x['crystal_group']] for x in lock])
        rng=np.random.default_rng(old_seed(panel))
        n=len(gs)
        weights=rng.multinomial(n,np.full(n,1/n),size=4000)
        samples={}
        for f in (.5,.75):
            k=round(n*f)
            v=np.zeros((1000,n),dtype=int)
            for i in range(len(v)):v[i,rng.choice(n,size=k,replace=False)]=1
            samples[k*4]=v
        out[s]={}
        for d in DECS:
            tape={}
            for a in ARMS:
                z=read(f'statistics/cells/{panel}_{a}_{d}.json')
                x=z['rows']; legacy=read(P64/f'runs/{panel}/metrics/statistics.json')['arms'][f'{a}:{d}']
                assert [q['request'] for q in x]==[q['request_id'] for q in lock] and len(x)==500
                assert not z['legacy_mismatches'],z['legacy_mismatches']
                rows_count.update(z['errors'])
                if not z['sample_cif_structure_agreement'] or z['sample_cif_structure_agreement'][1] is not True: rows_count['sample_cif_error']+=1
                counts={}; result={}; pars={}
                fixed=catalogue(x,weights,lookup,500,'supervised',True)
                for scope in SCOPES:
                    exact=catalogue(x,np.ones((1,n),dtype=int),lookup,500,scope)
                    counts[scope]={k:int(round(v[0]*5)) for k,v in exact.items()}
                    result[scope]=catalogue(x,weights,lookup,500,scope)
                    pars[scope]={m:catalogue(x,w,lookup,m,scope) for m,w in samples.items()}
                assert {k:counts['supervised'][k] for k in FIELDS}=={k:legacy[k] for k in FIELDS}
                tape[a]=(counts,result,fixed,pars,x)
                reps=[r for r in x if r['representative']==r['id']]
                dedup={k:len({r[k] for r in x if r.get(k)}) for k in ('text_sha','graph_sha','end_sha','cif_sha')}
                tables.append(dict(seed=s,arm=a,dec=d,n=500,**counts['supervised'],
                        **{f'{k}_{f}':counts[k][f] for k in SCOPES if k!='supervised' for f in ('novel','joint')},
                        **{f'{k}_formula_novel':sum(r['formula'] not in symbol_ref[k] for r in reps) for k in SCOPES},
                        **{f'{k}_matched_reqs':sum(r['ref'].get(k) is not None for r in x) for k in SCOPES},
                        **dedup,graph_eligible=sum(r['graph_sha'] is not None for r in x),
                        full=legacy['full'],parse=legacy['parse'],syntax=legacy['syntax'],c2_replay=legacy['raw_c2_pass'],
                        hit_good=legacy['hits']/legacy['proxy_n'],proxy_n=legacy['proxy_n'],mae=legacy['proxy_mae'],
                        geometry=legacy['geometry']['pair_distance_mean'] if 'pair_distance_mean' in legacy['geometry'] else next(iter(legacy['geometry'].values())),
                        clock=json.dumps(legacy['clock'])))
            for b,a in combinations(ARMS,2):
                comp=f'{a}-{b}:{d}'
                out[s][comp]={}
                for scope in ('supervised','union'):
                    out[s][comp][scope]={}
                    for k in FIELDS:
                        fa,va,rawa,pa,xa=tape[a]
                        fb,vb,rawb,pb,xb=tape[b]
                        point=(fa[scope][k]-fb[scope][k])/5.
                        vv=va[scope][k]-vb[scope][k]
                        rr=rawa[k]-rawb[k]
                        if scope=='supervised' and a=='A5':
                            history=read(P64/f'runs/{panel}/metrics/statistics.json')['comparisons'][comp][k]
                            assert np.allclose(rr,history['bootstrap'],atol=1e-12), (s,comp,k)
                        res=summarize(point,vv,rr)
                        if k in ('joint','novel'):
                            res['subsample']={m:dict(mean=float((pa[scope][m][k]-pb[scope][m][k]).mean()),
                                ci=bounds(pa[scope][m][k]-pb[scope][m][k])) for m in (248,376) if m in pa[scope]}
                        out[s][comp][scope][k]=res
                        memo.setdefault((comp,scope,k),[]).append((point,vv,rr))
    combined={}
    for (comp,scope,k),ls in memo.items():
        pos,a,b=zip(*ls)
        pos=np.asarray(pos)
        avg=float(pos.mean()); sd=float(pos.std(ddof=1)); se=sd/np.sqrt(len(pos))
        obj=summarize(avg,np.mean(a,axis=0),np.mean(b,axis=0))
        obj.update(seeds=pos.tolist(),sd=sd,seed95=[avg-q*se for q in (t.ppf(.975,2),-t.ppf(.975,2))])
        combined.setdefault(comp,{}).setdefault(scope,{})[k]=obj
    table('statistics/formal_endpoints.csv',tables)
    write('statistics/paired_reaudit.json',dict(bootstrap_count=4000,request_groups=125,errors=rows_count,seeds=out,combined=combined))
    print('Raw point counts, archived 4000 bootstrap draws and rematching verified',len(tables),flush=True)

if __name__=='__main__':main()
