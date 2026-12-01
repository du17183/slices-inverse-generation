"""P63 adaptation of the frozen P62 structure evaluator, with stage-specific rosters."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import itertools
import math
import os
from pathlib import Path
import time
import warnings

import numpy as np
from pymatgen.core import Composition,Structure
from pymatgen.analysis.structure_matcher import StructureMatcher
from scipy.cluster.hierarchy import fcluster,linkage
from scipy.spatial.distance import squareform

from p63 import H as P63,E,read,write,sha,seed as sid,root
from geometry38 import metric,profile
from serialize62 import BOS,EOS,read_events,dependencies,local_metrics,digest_orbit,certificate

COMPARE=('A5:A2','A5:A3','A5:A4','A5:A1','A5:A0','A5:A6')


def load_reference():
    path=E/'P26_dataset_reconstruction/reports/P26_dataset_A_manifest.csv'
    with path.open() as f:
        rows=[r for r in csv.DictReader(f) if r['Split']=='train']
    assert len(rows)==1903
    table=defaultdict(list)
    for row in rows:
        assert hashlib.sha256(row['CIF'].encode()).hexdigest()==row['CIF_SHA256']
        table[Composition(row['Composition']).reduced_formula].append((row['Group_ID'],row['CIF']))
    return table,path


def geo_job(job):
    sid_,struct=job
    try:
        x=profile(Structure.from_dict(struct))
        return sid_,[np.asarray(d).tolist() for d in x],None
    except Exception as e:
        return sid_,None,repr(e)


def geom_metrics(profiles):
    if len(profiles)<2:
        return None
    pair,angle=metric(profiles)
    tri=np.triu_indices(len(pair),1)
    near=pair.copy()
    np.fill_diagonal(near,np.inf)
    cls=fcluster(linkage(squareform((pair+pair.T)*.5,checks=False),method='complete'),t=.2,criterion='distance')
    a=angle[tri]
    a=a[np.isfinite(a)]
    return dict(pair=float(pair[tri].mean()),nearest=float(near.min(1).mean()),
                angle=float(a.mean()) if len(a) else None,clusters=int(len(set(cls))))


def prop_err(r,p):
    x=r.get('eform_proxy')
    return abs(x-p['target']) if r['reasonable'] and x is not None and math.isfinite(x) else None


def outcome_report(row,plan):
    if row['first_eos'] is None or row['readout_status']!='OK':
        return None
    try:
        ids=[BOS,*row['token_ids'][:row['first_eos']+1]]
        es=read_events(ids)
        edges=[q for q in es if q[1]=='EDGE']
        dep,inc=dependencies(edges)
        decl={e[5][0]:e[2] for e in es if e[1]=='NODE'}
        a=local_metrics(list(range(len(edges))),edges,dep,inc,decl)
        a['orbit']=digest_orbit(certificate(ids,es))
        a['J_over_uniform']=3*a['J']/(len(edges)+1) if a['J'] is not None else None
        a.update(node_count=len(decl),edge_count=len(edges),self_edges=sum(e[5][0]==e[5][1] for e in edges))
        links={j:set() for j in decl}
        for event in edges:
            u,v=event[5][:2]
            links[u].add(v)
            links[v].add(u)
        seen=set()
        components=0
        for node in links:
            if node in seen:
                continue
            components+=1
            frontier=[node]
            while frontier:
                k=frontier.pop()
                if k not in seen:
                    seen.add(k)
                    frontier.extend(links[k]-seen)
        a['components']=components
        return a
    except (ValueError,AssertionError,KeyError,IndexError):
        return None


def pct_interval(values,alpha=.05):
    return np.quantile(values,[alpha/2,1-alpha/2]).tolist() if len(values) else None


def analyze(panel):
    H=root(panel)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    warnings.filterwarnings('ignore',module='pymatgen')
    started=time.monotonic()
    plan=read('configs/plan.json')
    jobs={v['arm']:v for v in read('manifests/generation_jobs.json').values() if v['panel']==panel}
    first=next(iter(jobs.values()))
    decoders=first['decoders']
    roster=read(first['requests'])
    n=len(roster)
    assert all(x['decoders']==decoders and x['requests']==first['requests'] for x in jobs.values())
    headers={'weights':{a:read(v['state']) for a,v in jobs.items()}}
    assert len(roster)==n
    table,refpath=load_reference()
    reference={}
    referror=defaultdict(list)
    matcher=StructureMatcher(ltol=.2,stol=.3,angle_tol=5)
    structures={}
    stats={}
    all_rows={}
    for arm,decoder in itertools.product(headers['weights'],decoders):
        group=headers['weights'][arm]
        start=time.process_time()
        dedup=defaultdict(list)
        output=[]
        status=Counter()
        errors=[]
        for item in roster:
            case=H/f"reconstruction/results/{arm}/{decoder}/{item['candidate_id']:04d}.json"
            r=read(case)
            assert r['request_id']==item['request_id'] and r['checkpoint_sha']==group['sha']
            status[r['status']]+=1
            q=dict(candidate=r['candidate_id'],id=r['sample_id'],group=r['crystal_group'],
                   reasonable=r['reasonable'],full=r['full_reconstruction'],syntax=r['syntax_valid'],
                   parse=r['parse_ok'],c2=r['c2_replay_pass'],match=None,representative=None,novel=None,
                   formula=r.get('composition'),proxy_error=prop_err(r,plan),
                   order=outcome_report(r,plan),status=r['status'],first_eos=r['first_eos'],
                   dead_step=r['dead_step'],readout_status=r['readout_status'],c2_failure=r['c2_failure'])
            if r['reasonable']:
                try:
                    raw=read(Path(r['evidence_dir'])/r['structure_json'])
                    structure=Structure.from_dict(raw)
                    f=r['composition']
                    if f not in reference:
                        reference[f]=[]
                        for ident,cif in table.get(f,[]):
                            try:
                                reference[f].append((ident,Structure.from_str(cif,fmt='cif')))
                            except Exception as exc:
                                referror[f].append([ident,repr(exc)])
                    def equal(a,b):
                        return matcher.fit(a,b) and matcher.fit(b,a)
                    match=next((g for g,v in reference[f] if equal(structure,v)),None)
                    rep=next((g for g,v in dedup[f] if equal(structure,v)),None)
                    if rep is None:
                        rep=r['sample_id']
                        dedup[f].append((rep,structure))
                        structures[rep]=raw
                    q.update(match=match,representative=rep,novel=(False if match else None if f in referror else True))
                except (ValueError,RuntimeError,ArithmeticError,IndexError,KeyError) as exc:
                    errors.append([r['sample_id'],repr(exc)])
            output.append(q)
        duration=time.process_time()-start
        # Use the first chronological representative exactly as in the point estimate.
        unq={r['id']:r for r in output if r['representative']==r['id']}
        err=[z['proxy_error'] for z in output if z['proxy_error'] is not None]
        local=[z['order'] for z in output if z['order'] is not None]
        errors_phase=Counter()
        for row in output:
            why=row['c2_failure']
            if isinstance(why,list):
                _,phase,token=why
                errors_phase[f'{phase}:EOS' if token=='<' else phase]+=1
            elif why:
                errors_phase[row['readout_status'] if row['readout_status']!='OK' else 'PARSER_EXCEPTION']+=1
        costs=[read(H/f'generation/{arm}/{decoder}/block_{b:03}.json')['timing'] for b in range(n//plan['gen_batch'])]
        result_paths=[H/f"reconstruction/results/{arm}/{decoder}/{r['candidate_id']:04d}.json" for r in roster]
        result_rows=[read(path) for path in result_paths]
        beginning=(H/f'generation/{arm}/{decoder}/block_000.json').stat().st_mtime-costs[0]['wall_complete_s']
        flow_observed=max(path.stat().st_mtime for path in result_paths)-beginning
        assert flow_observed>0
        stats[f'{arm}:{decoder}']=dict(n=n,reasonable=sum(r['reasonable'] for r in output),cif=sum(r['full'] for r in output),
             syntax=sum(r['syntax'] for r in output),parse=sum(r['parse'] for r in output),c2=sum(r['c2'] for r in output),
             unique=len(unq),novel=sum(r['novel'] is True for r in unq.values()),
             seen_unique=sum(r['match'] is not None for r in unq.values()),matched_requests=sum(r['match'] is not None for r in output),
             uncertified=sum(r['novel'] is None for r in unq.values()),matcher_errors=errors,flow_status=status,
             property_n=len(err),prop_mae=float(np.mean(err)) if err else None,hits=sum(a<=plan['attribute_halfwidth'] for a in err),
             order_n=len(local),order_distinct_graphs=len(set(q['orbit'] for q in local)),prefix_failures=errors_phase,
             components=dict(Counter(x['components'] for x in local)),
             order_stats={name:float(np.mean(vals)) if vals else None for name in (
                    'J','max_gap','mean_token_gap','mean_node_event_gap','mean_node_reference','max_node_reference','node_count','edge_count','self_edges','J_over_uniform')
                    for vals in [[r[name] for r in local if r[name] is not None]]},
             composition=dict(Counter(r['formula'] for r in unq.values())),
             gpu_device_s=sum(r['device_span_s'] for r in costs),gpu_generation_wall_s=sum(r['wall_complete_s'] for r in costs),
             gpu_physical_forward=sum(r['physical_steps'] for r in costs),
             output_tokens=sum(r['actual_consumed_tokens'] for r in costs),
             cpu_time_s=sum(r.get('worker_cpu_s') or 0 for r in result_rows),
             unmeasured_cpu_count=sum(r.get('worker_cpu_s') is None for r in result_rows),
             reconstruction_wall_service_s=sum(r['wall_external_s'] for r in result_rows),
             matching_plus_accounting_cpu_s=duration,observed_mixed_queue_e2e_s=flow_observed)
        all_rows[f'{arm}:{decoder}']=output
        write(H/f'metrics/matches_{arm}_{decoder}.json',output)
        print(f'{arm}:{decoder} novelty complete',stats[f'{arm}:{decoder}']['novel'],flush=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        descriptors=list(pool.map(geo_job,structures.items(),chunksize=4))
    write(H/'metrics/geometry_fingerprints.json',descriptors)
    profiles={a:x for a,x,e in descriptors if x is not None}
    errors={a:e for a,x,e in descriptors if e is not None}
    for arm,decoder in itertools.product(jobs,decoders):
        label=f'{arm}:{decoder}'
        features=[profiles[r['id']] for r in all_rows[label] if r['id']==r['representative'] and r['id'] in profiles]
        stats[label]['geometry_unmatched_size']=len(features)
        stats[label]['geometry_unmatched']=geom_metrics(features)
        eo=[r['first_eos']+1 for r in all_rows[label] if r['first_eos'] is not None]
        stats[label]['eos_quantiles']=np.quantile(eo,[.05,.5,.95]).tolist() if eo else None
        measured=[r for b in sorted((H/f'generation/{arm}/{decoder}').glob('block_*.json')) for r in read(b)['records']]
        ee=[r['unmasked_entropy_mean'] for r in measured if 'unmasked_entropy_mean' in r]
        stats[label]['trajectory_entropy']=float(np.mean(ee)) if ee else None
    comparisons={}
    gcomp={}
    comps={}
    groups=sorted(set(r['crystal_group'] for r in roster))
    keys={k:i for i,k in enumerate(groups)}
    rng=np.random.default_rng(plan['bootstrap_seed'])
    weights=rng.multinomial(len(groups),[1/len(groups)]*len(groups),size=plan['bootstrap_count'])
    group_lookup=np.array([keys[r['crystal_group']] for r in roster])
    sensitivity={}
    if panel.isdigit():
        for fraction in (.5,.75):
            k=round(fraction*len(groups))
            perm=np.zeros((1000,len(groups)),dtype=int)
            for j in range(len(perm)):
                perm[j,rng.choice(len(groups),size=k,replace=False)]=1
            sensitivity[k]=perm
    for dec in decoders:
        for key in COMPARE:
            a,b=key.split(':')
            if a not in jobs or b not in jobs:
                continue
            l,r=[all_rows[f'{q}:{dec}'] for q in (a,b)]
            sa,sb=[stats[f'{q}:{dec}'] for q in (a,b)]
            name=f'{a}-{b}:{dec}'
            comparisons[name]=paired(l,r,weights,group_lookup,n,sa,sb)
            if sensitivity:
                comparisons[name]['without_replacement']={}
                for g,m in sensitivity.items():
                    sub=paired(l,r,m,group_lookup,4*g,sa,sb)['novel_bootstrap']
                    comparisons[name]['without_replacement'][str(4*g)]=dict(
                        mean=float(np.mean(sub)),interval=pct_interval(sub))
            gcomp[name],comps[name]=geometry(l,r,profiles,weights,group_lookup,
                  np.random.default_rng(sid('bootstrap shape',name)))
            print(name,'stats complete',flush=True)
    generated_data={}
    if panel.startswith('diagnostic'):
        import torch
        ref= root('diagnostic_0000')/'diagnostic_logits/A0.pt'
        p=torch.load(ref,map_location='cpu',weights_only=True)
        baseline=p['logits'].log_softmax(-1)
        for arm in jobs:
            v=torch.load(H/f'diagnostic_logits/{arm}.pt',map_location='cpu',weights_only=True)
            assert torch.equal(p['labels'],v['labels'])
            logq=v['logits'].log_softmax(-1)
            generated_data[arm]=dict(kl_frozen_to_current=float((baseline.exp()*(baseline-logq)).sum(-1).mean()),
                entropy_current=float(-(logq.exp()*logq).sum(-1).mean()),fixed_tokens=len(logq))
    write(H/'metrics/formal_statistics.json',dict(teacher_forced=generated_data,arms=stats,comparisons=comparisons,geometry=gcomp,
         same_composition_geometry=comps,geometry_failures=errors,reference_error=referror,
         ref=dict(n=1903,path=str(refpath),sha=sha(refpath)),groups=len(groups),wall_s=time.monotonic()-started))


def paired(left,right,weights,lookup,n,sa,sb):
    seen=weights[:,lookup]>0
    def mat(rows):
        rep={r['representative'] for r in rows if r['representative'] is not None}
        ids={x:i for i,x in enumerate(sorted(rep))}
        catalog=[[] for x in ids]
        novel=[False]*len(ids)
        for i,r in enumerate(rows):
            if r['representative'] in ids:
                j=ids[r['representative']]
                catalog[j].append(i)
                if r['id']==r['representative']:
                    novel[j]=r['novel'] is True
        return np.column_stack([seen[:,g].any(axis=1) for g in catalog]) if catalog else np.zeros((len(seen),0),dtype=bool),novel
    lv,lnew=mat(left)
    rv,rnew=mat(right)
    lnew=np.asarray(lnew,dtype=bool)
    rnew=np.asarray(rnew,dtype=bool)
    diff=(lv[:,lnew].sum(1)-rv[:,rnew].sum(1))*100/n
    uniq=(lv.sum(1)-rv.sum(1))*100/n
    reasonable=np.asarray([int(a['reasonable'])-int(b['reasonable']) for a,b in zip(left,right,strict=True)])
    rhs=weights[:,lookup]
    rav=rhs@reasonable*100/n
    prop=np.array([a['proxy_error']-b['proxy_error'] if a['proxy_error'] is not None and b['proxy_error'] is not None else np.nan
                   for a,b in zip(left,right,strict=True)])
    eligible=np.isfinite(prop)
    covered=rhs[:,eligible].sum(1)
    pv=(rhs[covered>0][:,eligible]@prop[eligible])/covered[covered>0] if eligible.any() else []
    point=(sa['novel']-sb['novel'])*100/n
    raw=pct_interval(diff)
    return dict(novel_bootstrap=diff.tolist(),delta_novel_pp=point,ci_novel=raw,centered_novel=(np.asarray(raw)+point-diff.mean()).tolist(),
                adjusted_novel=pct_interval(diff,.05/3),delta_uniq_pp=(sa['unique']-sb['unique'])*100/n,ci_unique=pct_interval(uniq),
                delta_reasonable_pp=float(reasonable.mean()*100),ci_reasonable=pct_interval(rav),
                proxy_common_n=int(eligible.sum()),proxy_delta=float(prop[eligible].mean()) if eligible.any() else None,
                ci_proxy=pct_interval(pv),delta_effective_hit_pp=(sa['hits']-sb['hits'])*100/n,
                delta_matched_requests_pp=(sa['matched_requests']-sb['matched_requests'])*100/n)


def geometry(left,right,profiles,weights,lookup,rng):
    groups=[]
    for rows in (left,right):
        reps=sorted({r['representative'] for r in rows if r['representative'] in profiles})
        by={r:i for i,r in enumerate(reps)}
        f=[profiles[r] for r in reps]
        present=[set() for _ in f]
        form={}
        for l,r in enumerate(rows):
            if r['representative'] in by:
                j=by[r['representative']]
                present[j].add(int(lookup[l]))
                form.setdefault(r['formula'],set()).add(j)
        groups.append((f,present,form))
    n=min(len(x[0]) for x in groups)
    if n<2:
        return dict(n=n),{}
    fixed=[]
    matrices=[]
    existing=[]
    for f,mem,form in groups:
        names=('pair','nearest','angle','clusters')
        estimates=defaultdict(list)
        dmetric=metric(f)[0]
        for _ in range(32):
            idx=rng.choice(len(f),n,replace=False)
            z=geom_metrics([f[i] for i in idx])
            for k in names:
                if z[k] is not None:
                    estimates[k].append(z[k])
        fixed.append({k:float(np.mean(v)) if v else None for k,v in estimates.items()})
        matrices.append(dmetric)
        existing.append(np.column_stack([(weights[:,sorted(v)]>0).any(1) for v in mem]))
    estimates=[]
    for a,b in zip(*existing,strict=True):
        x=np.flatnonzero(a)
        y=np.flatnonzero(b)
        k=min(len(x),len(y))
        if k<2:
            continue
        pair=[]
        for z,d in zip((x,y),matrices,strict=True):
            ix=rng.choice(z,k,replace=False)
            pair.append(float(d[np.ix_(ix,ix)].sum()/(k*(k-1))))
        estimates.append(pair[0]-pair[1])
    same={}
    for formula in set(groups[0][2])&set(groups[1][2]):
        sets=[sorted(x[2][formula]) for x in groups]
        k=min(map(len,sets))
        if k<2:
            continue
        q=[[] for _ in sets]
        for i,d in enumerate(matrices):
            for _ in range(32):
                a=rng.choice(sets[i],k,replace=False)
                q[i].append(d[np.ix_(a,a)].sum()/(k*(k-1)))
        same[formula]=dict(n=k,means=[float(np.mean(x)) for x in q])
    return dict(n=n,left=fixed[0],right=fixed[1],pair_ci=pct_interval(estimates)),same


if __name__=='__main__':
    import sys
    analyze(sys.argv[1])
