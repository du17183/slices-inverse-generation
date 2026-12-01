"""P63-compatible structural analysis with an explicit unique-and-hit endpoint."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import itertools
import math
import os
from pathlib import Path
import time
import warnings

import numpy as np
from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher
from analyze63_v2 import load_reference, geo_job, geom_metrics, geometry, pct_interval

from p64 import H, BATCH, WIDTH, read, write, root, seed


def joint_class_map(rows):
    catalog={}
    for i,r in enumerate(rows):
        k=r['representative']
        if k is None:
            continue
        if k not in catalog:
            catalog[k]=dict(indices=[],hits=[],novel=False)
        v=catalog[k]
        v['indices'].append(i)
        if k==r['id']:
            v['novel']=r['novel'] is True
        if r['hit']:
            v['hits'].append(i)
    return catalog


def analyze_arm(panel,j,dec,reference,table,errors,matcher):
    start=time.monotonic()
    d=root(panel)
    arm=j['label']; target=j['target']
    roster=read(j['requests'])
    dd=d/f'reconstruction/results/{arm}/{dec}'
    output=[]; structures={}; by=defaultdict(list); counts=Counter(); durations=[]
    for r in roster:
        f=dd/f"{r['candidate_id']:04d}.json"
        z=read(f)
        assert z['request_id']==r['request_id'] and z['checkpoint_sha']==j['identity']
        assert r['candidate_id']==len(output)
        counts[z['status']]+=1
        value=z.get('eform_proxy')
        value=value if z['reasonable'] and value is not None and math.isfinite(value) else None
        deviation=None if value is None else abs(value-target)
        q=dict(id=z['sample_id'],candidate=r['candidate_id'],group=r['crystal_group'],
               reasonable=z['reasonable'],full=z['full_reconstruction'],parse=z['parse_ok'],syntax=z['syntax_valid'],
               c2=z['c2_replay_pass'],first_eos=z['first_eos'],status=z['status'],match=None,novel=None,
               representative=None,formula=z.get('composition'),prop=value,proxy_error=deviation,
               hit=deviation is not None and deviation<=WIDTH,worker_cpu_s=z.get('worker_cpu_s'),
               worker_wall_s=z['wall_external_s'])
        if z['reasonable']:
            assert z['sample_id'] not in structures
            formula=q['formula']
            try:
                raw=read(Path(z['evidence_dir'])/z['structure_json'])
                obj=Structure.from_dict(raw)
                if formula not in reference:
                    reference[formula]=[]
                    for i,text in table.get(formula,[]):
                        try:
                            reference[formula].append((i,Structure.from_str(text,fmt='cif')))
                        except Exception as exc:
                            errors[formula].append([i,repr(exc)])
                def matches(v):
                    return matcher.fit(obj,v) and matcher.fit(v,obj)
                same=next((i for i,v in reference[formula] if matches(v)),None)
                rep=next((i for i,v in by[formula] if matches(v)),None)
                if rep is None:
                    rep=z['sample_id']
                    by[formula].append((rep,obj))
                    structures[rep]=raw
                q.update(match=same,reference_error=None,representative=rep,novel=False if same is not None else None if errors.get(formula) else True)
            except (ValueError,RuntimeError,ArithmeticError,IndexError,KeyError) as exc:
                q['reference_error']=repr(exc)
        output.append(q)
        durations.append(f.stat().st_mtime)
    classes=joint_class_map(output)
    good=[r for r in output if r['proxy_error'] is not None]
    formulas=Counter(r['formula'] for r in output if r['id']==r['representative'])
    traces=[d/f'generation/{arm}/{dec}/block_{i:03}.json' for i in range(len(roster)//BATCH)]
    costs=[read(x)['timing'] for x in traces]
    begin=traces[0].stat().st_mtime-costs[0]['wall_complete_s']
    measured=max(durations)-begin
    assert measured>0
    reps=[r for r in output if r['id']==r['representative']]
    def avg(k):
        return float(np.mean([r[k] for r in good])) if good else None
    count=sum(r['reasonable'] for r in output)
    stat=dict(n=len(roster),reasonable=count,unique=len(classes),
        full=sum(r['full'] for r in output),parse=sum(r['parse'] for r in output),syntax=sum(r['syntax'] for r in output),
        raw_c2_pass=sum(r['c2'] for r in output),novel=sum(v['novel'] for v in classes.values()),
        joint=sum(v['novel'] and bool(v['hits']) for v in classes.values()),matched=sum(r['match'] is not None for r in output),
        repeat=sum(r['representative'] is not None and r['representative']!=r['id'] for r in output),
        uncertified=sum(r['novel'] is None for r in reps),hits=sum(r['hit'] for r in output),
        proxy_n=len(good),proxy_mae=avg('proxy_error'),proxy_mean=avg('prop'),
        proxy_median=float(np.median([r['prop'] for r in good])) if good else None,
        proxy_quantiles=np.quantile([r['prop'] for r in good],[.05,.25,.5,.75,.95]).tolist() if good else None,
        status=counts,composition=formulas,
        composition_entropy=float(-sum((v/max(1,len(classes)))*math.log(v/max(1,len(classes))) for v in formulas.values())),
        clock=dict(wall_generation=sum(v['wall_complete_s'] for v in costs),gpu_event=sum(v['device_span_s'] for v in costs),
                   gpu_physical=sum(v['physical_steps'] for v in costs),tokens=sum(v['actual_consumed_tokens'] for v in costs),
                   recon_wall=sum(r['worker_wall_s'] for r in output),recon_cpu=sum(r['worker_cpu_s'] or 0 for r in output),
                   matching_s=time.monotonic()-start,stream_wall=measured))
    write(d/f'metrics/matches_{arm}_{dec}.json',output)
    return stat,structures,output


def boot_vectors(rows,weights,lookup,n):
    seen=weights[:,lookup]>0
    bn=len(weights)
    novel=np.zeros(bn)
    joint=np.zeros(bn)
    unique=np.zeros(bn)
    classes=joint_class_map(rows)
    for q in classes.values():
        cnt=seen[:,q['indices']].any(1)
        unique+=cnt
        if q['novel']:
            novel+=cnt
            if q['hits']:
                joint+=seen[:,q['hits']].any(1)
    ones=lambda k:weights[:,lookup]@np.asarray([r[k] for r in rows],dtype=float)
    return dict(novel=novel*100/n,joint=joint*100/n,unique=unique*100/n,
                hits=ones('hit')*100/n,reasonable=ones('reasonable')*100/n)


def comparison(left,right,profiles,weights,lookup,lr,rr,nominal,rng,sensitivity):
    a=boot_vectors(left,weights,lookup,nominal)
    b=boot_vectors(right,weights,lookup,nominal)
    point={}
    for k in a:
        v=a[k]-b[k]
        d=(lr[k]-rr[k])*100/nominal
        point[k]=dict(delta_pp=d,raw95=pct_interval(v),centered95=pct_interval(v-v.mean()+d),bootstrap=v.tolist())
    prop=np.array([(x['proxy_error']-y['proxy_error']) if x['proxy_error'] is not None and y['proxy_error'] is not None else np.nan
                   for x,y in zip(left,right,strict=True)])
    yes=np.isfinite(prop)
    if yes.any():
        w=weights[:,lookup[yes]]
        nz=w.sum(1)>0
        v=(w[nz]@prop[yes])/w[nz].sum(1)
        point['proxy']=dict(n=int(yes.sum()),mean=float(prop[yes].mean()),ci=pct_interval(v))
    else:
        point['proxy']=dict(n=0,mean=None,ci=None)
    point['geometry'],point['geometry_same_formula']=geometry(left,right,profiles,weights,lookup,rng)
    for m,w in sensitivity.items():
        v1=boot_vectors(left,w,lookup,m)
        v2=boot_vectors(right,w,lookup,m)
        point[f'without_replacement_{m}']={k:dict(mean=float((v1[k]-v2[k]).mean()),ci=pct_interval(v1[k]-v2[k])) for k in ('joint','novel')}
    return point


def analyze(panel,stage):
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    warnings.filterwarnings('ignore',module='pymatgen')
    count=read('configs/plan.json')['bootstrap_count']
    jobs={v['label']:v for v in read(f'manifests/{stage}_jobs.json').values() if v['panel']==panel}
    table,path=load_reference()
    cached={}; errors=defaultdict(list); structures={}; scores={}; rows={}
    matcher=StructureMatcher(ltol=.2,stol=.3,angle_tol=5)
    for arm,j in jobs.items():
        for dec in j['decoders']:
            k=f'{arm}:{dec}'
            s,v,e=analyze_arm(panel,j,dec,cached,table,errors,matcher)
            scores[k]=s
            structures.update(v)
            rows[k]=e
            print(panel,k,'novel',s['novel'],'joint',s['joint'],flush=True)
    with ProcessPoolExecutor(max_workers=5) as executor:
        descriptors=list(executor.map(geo_job,structures.items(),chunksize=4))
    profiles={k:v for k,v,e in descriptors if v is not None}
    write(root(panel)/'metrics/geometry_fingerprints.json',descriptors)
    for k,vs in rows.items():
        items=[profiles[r['id']] for r in vs if r['id']==r['representative'] and r['id'] in profiles]
        scores[k]['geometry']=geom_metrics(items)
        scores[k]['geometry_n']=len(items)
    comps={}
    if stage=='formal':
        r=read(next(iter(jobs.values()))['requests'])
        groups={k:i for i,k in enumerate(sorted({x['crystal_group'] for x in r}))}
        lookup=np.array([groups[x['crystal_group']] for x in r])
        rng=np.random.default_rng(seed('bootstrap',panel))
        w=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=count)
        sensitivity={}
        for frac in (.5,.75):
            k=round(len(groups)*frac)
            v=np.zeros((1000,len(groups)),dtype=int)
            for i in range(len(v)):
                v[i,rng.choice(len(groups),size=k,replace=False)]=1
            sensitivity[4*k]=v
        for dec in ('C0','C2'):
            pairs=[('A5',k) for k in ('A0','A1','A2','A3','A4')]
            if 'A6' in jobs:
                pairs += [('A6',k) for k in ('A0','A5','A3','A4','A7')]
            for a,b in pairs:
                l,f=f'{a}:{dec}',f'{b}:{dec}'
                comps[f'{a}-{b}:{dec}']=comparison(rows[l],rows[f],profiles,w,lookup,scores[l],scores[f],len(r),
                    np.random.default_rng(seed('geometry',panel,a,b,dec)),sensitivity)
    write(root(panel)/'metrics/statistics.json',dict(arms=scores,comparisons=comps,reference_error=errors))
    print(panel,'analysis complete',flush=True)


if __name__=='__main__':
    import sys
    analyze(sys.argv[2],sys.argv[1])
