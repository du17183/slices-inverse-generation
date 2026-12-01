"""Paired Crystal Group resampling with rebuilt greedy structure catalogues."""
from collections import Counter,defaultdict
from itertools import combinations
import numpy as np
from scipy.stats import t
from p66 import *
from geometry38 import metric
from analyze62 import geom_metrics

SCOPES=('strict','expanded','old')
IND=('unique','novel_strict','novel_expanded','novel_old','reasonable','full','hit')

def build_classes(tape,weights,lookup):
    available=weights[:,lookup]>0
    all_reps=np.zeros_like(available)
    hits=np.asarray([r['hit'] for r in tape])
    scope={k:np.zeros(len(weights),dtype=int) for k in SCOPES}
    for name in ('joint',):scope[name]=np.zeros(len(weights),dtype=int)
    later=[[] for _ in tape]
    for i,r in enumerate(tape):
        for j in r['assoc']: later[j].append(i)
    for i,r in enumerate(tape):
        if not r['flags']['reasonable'] or not r['novel']:continue
        idx=[i,*later[i]]
        chosen=available[:,i]
        all_reps[:,i]=chosen
        for field in SCOPES:
            if r['novel'][field]:
                scope[field]+=chosen
        if r['novel']['strict']:
            scope['joint']+=(available[:,idx][:,hits[idx]]&chosen[:,None]).any(1)
        available[:,idx]=available[:,idx]&~chosen[:,None]
    def wt(vals):
        return (weights[:,lookup]*np.asarray(vals)).sum(1)
    out={f'novel_{k}':scope[k] for k in SCOPES}
    out.update(unique=all_reps.sum(1),reasonable=wt([r['flags']['reasonable'] for r in tape]),
               full=wt([r['flags']['full_reconstruction'] for r in tape]),hit=wt(hits),joint=scope['joint'])
    assert np.array_equal(out['novel_strict'],out['novel_old'])
    return out,all_reps

def sample_mask(values,k,rng):
    if k==len(values): return values
    return rng.choice(values,k,replace=False)

def geom_pair(tapes,reps,rng,groups=4000):
    use=[]
    for a,b in zip(tapes,reps,strict=True):
        ids=np.flatnonzero(np.any(b,axis=0)&np.asarray([r['geometry'] is not None for r in a]))
        v=[a[i]['geometry'] for i in ids]
        D,_=metric(v) if len(v)>1 else (np.zeros((len(v),len(v))),None)
        np.fill_diagonal(D,0.)
        use.append((ids,v,D,b[:,ids]))
    mins=np.minimum(*[x[3].sum(1) for x in use])
    equal=[np.zeros(z[3].shape,dtype=np.float64) for z in use]
    for i,k in enumerate(mins):
        if k<2:continue
        for j,z in enumerate(use):
            ii=sample_mask(np.flatnonzero(z[3][i]),int(k),rng)
            equal[j][i,ii]=1.
    relevant=mins>=2
    values=[]
    for a,u in zip(equal,use,strict=True):
        x=a[relevant]
        y=((x@u[2])*x).sum(1)/(mins[relevant]*(mins[relevant]-1))
        values.append(y)
    return values[0]-values[1]

def caption_geom(tapes,reps,rng):
    h=[[(i,x['geometry'],x['formula']) for i,x in enumerate(a) if b[i] and x['geometry'] is not None]
            for a,b in zip(tapes,reps,strict=True)]
    n=min(map(len,h))
    pts=[]
    for chosen in h:
        r=defaultdict(list)
        for j in range(32):
            ii=sample_mask(np.arange(len(chosen)),n,rng)
            d=geom_metrics([chosen[i][1] for i in ii])
            for k,v in (d or {}).items():
                if v is not None:r[k].append(v)
        pts.append({k:float(np.mean(v)) for k,v in r.items()})
    groups=[]
    for chosen in h:
        z=defaultdict(list)
        for _,feat,f in chosen:z[f].append(feat)
        groups.append(z)
    common=[]
    for f in sorted(groups[0].keys()&groups[1].keys()):
        k=min(len(x[f]) for x in groups)
        if k<2:continue
        vals=[]
        for j,z in enumerate(groups):
            distances=[]
            for _ in range(32):
                ix=sample_mask(np.arange(len(z[f])),k,rng)
                distances.append(geom_metrics([z[f][i] for i in ix])['pair'])
            vals.append(float(np.mean(distances)))
        common.append(dict(formula=f,n_each=k,left=vals[0],right=vals[1]))
    return n,pts,common

def bi(x,a=.05):
    return np.quantile(x,[a/2,1-a/2]).tolist() if len(x) else None

def distinct_point(a,w,lookup,deg,n):
    return build_classes(a,w,lookup)

def computes(n,roster,s,arms,dec):
    seedtag=str(s)
    g={r:k for k,r in enumerate(sorted({r['crystal_group'] for r in roster}))}
    ix=np.asarray([g[r['crystal_group']] for r in roster])
    assert len(g)*4==n and all(np.count_nonzero(ix==i)==4 for i in g.values())
    rng=np.random.default_rng(sid('bootstrap',s,dec))
    point=np.ones((1,len(g)),dtype=int)
    weights=rng.multinomial(len(g),np.full(len(g),1/len(g)),size=4000)
    sensitivity={}
    for cap in (.5,.75):
        k=round(cap*len(g))
        wt=np.zeros((1000,len(g)),dtype=int)
        for i in range(len(wt)):wt[i,rng.choice(len(g),k,replace=False)]=1
        sensitivity[k*4]=wt
    store={}
    sums=[]
    for arm in arms:
        z=read(f'metrics/cells/{s}_{arm}_{dec}.json')
        a=z['rows'];assert z['n']==len(a)==n
        p,q=build_classes(a,point,ix)
        boot,reps=build_classes(a,weights,ix)
        sens={m:build_classes(a,w,ix)[0] for m,w in sensitivity.items()}
        pp={k:int(v[0]) for k,v in p.items()}
        store[arm]=dict(a=a,p=pp,r=q[0],b=boot,w=reps,sens=sens)
        good=[r for r in a if r.get('geometry') is not None and q[0][r['i']]]
        elig=[r for r in a if r['proxy'] is not None]
        timing=z['timing']
        formulas=Counter(r['formula'] for r in a if r.get('formula') and q[0][r['i']])
        form_pred=defaultdict(list)
        for r in elig:form_pred[r['formula']].append(r['proxy'])
        geom=geom_metrics([r['geometry'] for r in good]) or {}
        errors=Counter(str(r.get('c2_issue')[1]) + (':EOS' if r['c2_issue'][2]=='<' else '') if isinstance(r.get('c2_issue'),list) else str(r.get('c2_issue'))
                       for r in a if r.get('c2_issue') is not None)
        raw=[r['raw_graph'] for r in a if r.get('raw_graph') is not None]
        gpu_s=sum(t['device_span_s'] for t in timing)
        gwall=sum(t['wall_complete_s'] for t in timing)
        rec_s=sum(r.get('worker_s',0) for r in a)
        match_s=z['match_s']
        sort_s=sum(float(r['sort_s']) for r in rows('metrics/locality_per_structure.csv') if r['split']=='train' and r['arm']==arm)
        if arm in ARMS and s!='P62':
            tr=read(f'metrics/train_{s}_{arm}.json')['wall_s']
        else:tr=0.
        charged=sort_s+tr+gwall+rec_s/36+match_s
        act=sum(r.get('reconstruction_s') or 0 for r in a)
        reas=[r for r in a if r['flags']['reasonable']]
        reps_graph=Counter(r['graph_rep'] for r in reas if r.get('graph_rep') is not None)
        sums.append(dict(seed=s,arm=arm,decoder=dec,n=n,**pp,**{k:sum(r['flags'][k] for r in a) for k in
                    ('syntax_valid','parse_ok','c2_replay_pass')},
            strict_train_matches=sum('supervised' in r.get('ref',{}) for r in a),
            expanded_matches=sum(bool(r.get('ref')) for r in a),
            E2_classes=len(reps_graph),E2_covered=sum(reps_graph.values()),E2_unknown=sum(r.get('graph_unknown',False) for r in a),
            ordered_orbits=len({r['orbit'] for r in raw}),raw_graph_n=len(raw),formula_types=len(formulas),
            formula_hist=dict(formulas),c2_errors=dict(errors),
            proxy_n=len(elig),proxy_mae=float(np.mean([abs(r['proxy']-TARGET) for r in elig])) if elig else None,
            proxy_mean=float(np.mean([r['proxy'] for r in elig])) if elig else None,
            proxy_formula={f:dict(n=len(t),mae=float(np.mean(np.abs(np.asarray(t)-TARGET)))) for f,t in form_pred.items()},
            geometry=geom,graph_locality={k:float(np.mean([r[k] for r in raw if r[k] is not None])) for k in
                ('J','J_ratio','mean_token_gap','mean_node_reference','max_node_reference') if any(r[k] is not None for r in raw)},
            avg_actual_tokens=float(np.mean([r.get('token_count',0) for r in a])),
            gen_gpu_s=gpu_s,gen_wall_s=gwall,gpu_physical=sum(t['physical_steps'] for t in timing),
            cpu_reconstruction_wall_sum=rec_s,cpu_reconstruction_s=act,cpu_parser_s=sum((r.get('parse_s') or 0) for r in a),
            cpu_sum=sum(r.get('worker_cpu',0) for r in a),match_s=match_s,matcher_errors=z['errors'],statuses=z['status'],
            stream_s=z['stream_wall'],unique_per_min=pp['unique']*60/z['stream_wall'] if z['stream_wall'] else None,
            charged_per_min=pp['unique']*60/charged if charged>0 else None,
            novel_per_inference_GPUh=pp['novel_strict']*3600/gpu_s if gpu_s>0 else None))
    contrasts={};req={}
    if s=='P62':return sums,contrasts,req
    for b in arms:
        if b=='A3':continue
        l=store['A3'];r=store[b]
        k=f'A3-{b}:{dec}'
        m={}
        for u in IND:
            p=(l['p'][u]-r['p'][u])*100/n
            v=(l['b'][u]-r['b'][u])*100/n
            m[u]=dict(delta=float(p),raw95=bi(v),centered95=bi(v-v.mean()+p),
                      subsample={m:bi((l['sens'][m][u]-r['sens'][m][u])*100/m) for m in sensitivity})
            req.setdefault(k,{})[u]=v
        if b=='A2':
            n_equal,ps,common=caption_geom([l['a'],r['a']],[l['r'],r['r']],np.random.default_rng(sid('point pair metric',s,dec)))
            assert n_equal>1
            gp=geom_pair([l['a'],r['a']],[l['w'],r['w']],np.random.default_rng(sid('bootstrap metric',s,dec)))
            raw=ps[0]['pair']-ps[1]['pair']
            m['geometry']=dict(n_each=n_equal,TLS=ps[0],BFS=ps[1],delta=raw,ratio=ps[0]['pair']/ps[1]['pair'],
                           ci95=bi(gp),centered95=bi(gp-gp.mean()+raw),exact_formula=common)
        contrasts[k]=m
    return sums,contrasts,req

def main():
    host()
    plan=read('manifests/formal_execution.json')
    sums=[]; old_sums=[]; comparison={}; obs=defaultdict(list)
    for s in SEEDS:
        q=read(f'manifests/requests_{s}_{plan["n"]}.json')
        for dec in DECS:
            aa=[a for k,v in plan['weights'].items() if (w:=k.split(':'))[0]==str(s) and dec in v['decoders'] for a in w[1:]]
            x,y,z=computes(len(q),q,s,aa,dec)
            sums+=x
            scope=comparison.setdefault(s,{})
            scope.update(y)
            for w,v in z.items():obs[w].append(v)
            print('P66 bootstrap and rematch',s,dec,flush=True)
    q=read(P62/'manifests/requests.json')
    for dec in DECS:
        x,_,_=computes(len(q),q,'P62',ARMS,dec)
        old_sums+=x
    metrics={}
    for k,v in obs.items():
        out={}
        for f in IND:
            p=np.asarray([comparison[s][k][f]['delta'] for s in SEEDS])
            all=np.mean([x[f] for x in v],axis=0)
            sd=float(p.std(ddof=1))
            avg=float(p.mean())
            hz=float(t.ppf(.975,2)*sd/np.sqrt(3.))
            out[f]=dict(mean=avg,sd=sd,seed_points=p.tolist(),raw95=bi(all),centered95=bi(all-all.mean()+avg),
                seed95=[avg-hz,avg+hz])
        metrics[k]=out
    write('metrics/statistics.json',dict(n=plan['n'],formal=sums,P62=old_sums,contrasts=comparison,combined=metrics))

if __name__=='__main__':main()
