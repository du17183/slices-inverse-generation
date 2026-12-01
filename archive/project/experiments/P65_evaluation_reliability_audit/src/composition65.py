"""Composition shifts and overlap-weighted response from saved P64 endpoints."""
from collections import Counter,defaultdict
import warnings
import numpy as np
from pymatgen.core import Composition
from scipy.spatial.distance import jensenshannon
from scipy.stats import pearsonr,spearmanr
from p65 import *
from proxy_stats65 import models,corr

def js(a,b):
    keys=sorted(set(a)|set(b))
    if not (a and b): return None
    return float(jensenshannon([a.get(k,0) for k in keys],[b.get(k,0) for k in keys])**2)

def pool(rows,unique=False):
    return [r for r in rows if r['reasonable'] and r['prop'] is not None and (not unique or r['representative']==r['id'])]

def desc(x,bank,frequent):
    cs=Counter(r['formula'] for r in x)
    els=Counter()
    share=Counter(); systems=Counter()
    for r in x:
        c=Composition(r['formula'])
        els.update(str(e) for e in c.elements)
        share.update({str(e):float(p) for e,p in c.fractional_composition.items()})
        systems['-'.join(sorted(str(e) for e in c.elements))]+=1
    n=len(x)
    return dict(n=n,n_distinct_formula=len(cs),formula=cs,elements=els,atomic_fraction=share,systems=systems,
        n_elements_distribution=dict(Counter(len(Composition(r['formula']).elements) for r in x)),
        frequent_formula=sum(cs[f] for f in frequent)/n,training_formula=sum(cs[f] for f in bank)/n,
        new_formula=sum(cs[f] for f in cs if f not in bank)/n,
        matched=sum(r['match'] is not None for r in x)/n,
        geometric_repeats=sum(r['representative']!=r['id'] for r in x)/n)

def matched(a,b,p,unique=False,context=''):
    l,r=map(lambda v:pool(v,unique),(a,b))
    xx,yy=defaultdict(list),defaultdict(list)
    for i in l:xx[i['formula']].append(i)
    for i in r:yy[i['formula']].append(i)
    common=sorted(set(xx)&set(yy))
    weighted=[]
    for f in common:
        u,v=xx[f],yy[f]
        w=min(len(u),len(v)); ha=np.mean([i['hit'] for i in u]); hb=np.mean([i['hit'] for i in v])
        val=np.mean([i['prop'] for i in u])-np.mean([i['prop'] for i in v])
        # Formula-only target label is identical for both arms once matched.
        weighted.append(dict(formula=f,w=w,left_n=len(u),right_n=len(v),left_hit=float(ha),right_hit=float(hb),
                             hit_delta=float(ha-hb),P0_value_delta=float(val),B1_same_prediction=p[f]['B1']))
    out=dict(left_eval_n=len(l),right_eval_n=len(r),n_formula=len(common),mass=sum(z['w'] for z in weighted),
             raw_hit_left=float(np.mean([x['hit'] for x in l])),raw_hit_right=float(np.mean([y['hit'] for y in r])))
    for k in ('left_hit','right_hit','hit_delta','P0_value_delta'):
        if weighted:
            weights=np.asarray([w['w'] for w in weighted]); a=np.asarray([w[k] for w in weighted])
            rng=np.random.default_rng(seed('formula-match',context,unique))
            bi=rng.integers(len(a),size=(4000,len(a)))
            b=(a[bi]*weights[bi]).sum(1)/weights[bi].sum(1)
            out[k]=float(np.average(a,weights=weights));out[k+'_ci']=np.quantile(b,[.025,.975]).tolist()
        else:out[k]=None;out[k+'_ci']=None
    out['coverage_left']=out['mass']/len(l)
    out['coverage_right']=out['mass']/len(r)
    return out,weighted

def joint_conditional(tapes,ptarget,method):
    ds=[pool(rows) for rows in tapes]
    f=[{x['formula'] for x in r} for r in ds]
    sources=sorted(set.intersection(*f))
    raw=defaultdict(lambda:defaultdict(list))
    for t,rs in zip(ptarget,ds):
        for r in rs:raw[r['formula']][t].append(r)
    detail=[]
    for f in sources:
        z=raw[f]
        means=[np.mean([x['prop'] for x in z[t]]) for t in ptarget]
        w=min(len(a) for a in z.values())
        detail.append((w,means[-1]-means[0]))
    out=dict(n_formula=len(detail),common_mass=sum(w for w,_ in detail),
        center_range=float(ptarget[-1]-ptarget[0]), high_minus_low=float(np.average([k for _,k in detail],weights=[w for w,_ in detail])) if detail else None)
    return out

def validate_pairing():
    jobs=read(P64/'manifests/develop_jobs.json')
    summary=[]
    for s in SEEDS:
        desc=read(jobs[f'dev_{s}:F']['requests'])
        def key(x):
            return tuple(x[a] for a in ('request_id','sampling_seed','target_system','crystal_group','candidate_id','block'))
        for arm in ('F','M','K'):
            for tag,panel in [('low',f'resp_{s}_low'),('high',f'resp_{s}_high'),('center',f'dev_{s}')]:
                j=jobs[f'{panel}:{arm}']
                assert sha(j['requests'])==j['request_sha']
                ro=read(j['requests'])
                assert list(map(key,ro))==list(map(key,desc))
                tape=read(P64/f'runs/{panel}/metrics/matches_{arm}_C2.json')
                assert [(x['candidate'],x['group']) for x in tape]==[(x['candidate_id'],x['crystal_group']) for x in ro]
                summary.append(dict(seed=s,arm=arm,panel=panel,target=j['target'],n=len(ro),request_SHA=j['request_sha']))
    table('composition_analysis/condition_pairing.csv',summary)

def main():
    cpu()
    validate_pairing()
    warnings.filterwarnings('ignore',module='pymatgen')
    allrows={}; scope={}; pairrows=[]; shifts=[]; all_summary=[]; resp=[]
    train=Counter(r['formula'] for r in rows('reference_library/reference_manifest.csv') if r['collection']=='supervised')
    freq={f for f,n in train.items() if n>=3}
    for s in SEEDS:
        for arm in ARMS:
            for d in DECS:
                x=read(f'statistics/cells/formal_{s}_{arm}_{d}.json')['rows']
                allrows[(s,'formal',arm,d)]=x
        for target in ['low','center','high']:
            panel=f'dev_{s}' if target=='center' else f'resp_{s}_{target}'
            for arm in ['F','M','K']:
                allrows[(s,target,arm,'C2')]=read(P64/f'runs/{panel}/metrics/matches_{arm}_C2.json')
    fs=sorted({r['formula'] for x in allrows.values() for r in pool(x)})
    m,_,_=models()
    p=dict(zip(fs,m(fs)))
    table('composition_analysis/generator_formula_baselines.csv',[dict(formula=f,**p[f]) for f in fs])
    for k,x in allrows.items():
        good=pool(x)
        z=desc(good,train,freq)
        for r in good:
            r['baseline']=p[r['formula']]['B1']
        z.update(raw_hit=sum(r['hit'] for r in x)/len(x),hits_among_evaluable=float(np.mean([r['hit'] for r in good])),
           B1_hit_all=sum(abs(r['baseline']-dict(low=-1.35,center=-1.,high=-.65,formal=-1.)[k[1]])<=.35 for r in good)/len(x))
        scope[':'.join(map(str,k))]=z
        c=Counter(r['text_sha'] for r in good if r.get('text_sha'))
        gs=Counter(r['graph_sha'] for r in good if r.get('graph_sha'))
        geo=Counter(r['representative'] for r in good)
        z['same_geometry_different_ordered_graph']=sum(len({q['graph_sha'] for q in good if q['representative']==cl and q.get('graph_sha')})>1 for cl,n in geo.items() if n>1)
        z['n_text_repeats']=sum(v-1 for v in c.values())
        z['n_graph_repeats']=sum(v-1 for v in gs.values())
        top=' '.join(f'{a}:{b}' for a,b in Counter(z['formula']).most_common(8))
        all_summary.append(dict(seed=k[0],condition=k[1],arm=k[2],decoder=k[3],
            **{name:value for name,value in z.items() if not isinstance(value,dict)},top_formulas=top))
    for s in SEEDS:
        for d in DECS:
            for a,b in [('A2','A0'),('A5','A0'),('A5','A4'),('A5','A3'),('A4','A0')]:
                aa=(s,'formal',a,d);bb=(s,'formal',b,d)
                v=scope[':'.join(map(str,aa))];w=scope[':'.join(map(str,bb))]
                pjs={k:js(v[k],w[k]) for k in ('formula','elements','atomic_fraction','systems')}
                for uniq in [False,True]:
                    context=f'{s}-{a}-{b}-{d}'
                    u,det=matched(allrows[aa],allrows[bb],p,uniq,context)
                    shifts.append(dict(seed=s,contrast=a+'-'+b,dec=d,unique=uniq,**u,**pjs))
                    pairrows.extend(dict(seed=s,contrast=a+'-'+b,dec=d,unique=uniq,**rr) for rr in det)
        targets=(-1.35,-1.,-.65)
        for arm in ['F','M','K']:
            tapes=[allrows[(s,tag,arm,'C2')] for tag in ('low','center','high')]
            valid=[pool(x) for x in tapes]
            pred=[i['prop'] for z in valid for i in z]; y=[t for t,z in zip(targets,valid) for _ in z]
            n=joint_conditional(tapes,targets,arm)
            resp.append(dict(seed=s,arm=arm,**n,pearson=corr(pearsonr,y,pred),spearman=corr(spearmanr,y,pred),
              slope=float(np.polyfit(targets,[np.mean([r['prop'] for r in z]) for z in valid],1)[0]),
              all_hit=[sum(r['hit'] for r in x)/len(x) for x in tapes],
              B1_all_hit=[scope[f'{s}:{tag}:{arm}:C2']['B1_hit_all'] for tag in ('low','center','high')],
              low_high_formula_JS=js(Counter(r['formula'] for r in valid[0]),Counter(r['formula'] for r in valid[-1])),
              valid_n=list(map(len,valid)),fixed_center_hit_all=[sum(abs(r['prop']+1)<=.35 for r in good)/100 for good in valid]))
    table('composition_analysis/composition_distributions_summary.csv',all_summary)
    table('composition_analysis/formula_matched_pairs.csv',pairrows)
    table('composition_analysis/composition_matched_effects.csv',shifts)
    write('composition_analysis/detail.json',dict(distribution=scope,matched=shifts,response=resp))
    table('composition_analysis/condition_response.csv',resp)
    print('archived composition analyses',len(allrows),len(fs),flush=True)

if __name__=='__main__': main()
