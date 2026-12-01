"""Predeclared replication, mechanism and deployment summaries."""
from collections import defaultdict
import csv
import gzip
from itertools import product
import json
import math
from statistics import mean,stdev

import numpy as np
from scipy.stats import t

from p63 import H,ARMS,TRAIN_SEEDS,MILESTONES,ckpt,read,root,seed,write


COMPARISONS=('A2','A3','A4','A1','A0','A6')
GROUPS={'Replication':('A2',),'Mechanism':('A3','A4','A1'),'Deployment':('A0','A6')}


def ci(v,alpha=.05):
    return np.quantile(v,[alpha/2,1-alpha/2]).tolist()


def stats_of(v):
    return dict(mean=float(np.mean(v)),median=float(np.median(v)),q=np.quantile(v,[.05,.25,.75,.95]).tolist())


def panel_summary():
    panels={p:read(root(p)/'metrics/formal_statistics.json')
         for p in [*(str(sd) for sd in TRAIN_SEEDS),*(f'equal_{sd}' for sd in TRAIN_SEEDS),
                    *(f'diagnostic_{i:04d}' for i in (0,500,1000,1500,2000))]}
    comparisons={}
    for c,d in product(COMPARISONS,('C0','C2')):
        key=f'A5-{c}:{d}'
        counts=[panels[str(sd)]['comparisons'][key] for sd in TRAIN_SEEDS]
        gvec=[panels[str(sd)]['geometry'][key] for sd in TRAIN_SEEDS]
        # Separate geometry ratios preserve the equal size per-seed restriction.
        geo=[r['left']['pair']/r['right']['pair']
            if r.get('left',{}).get('pair') is not None and r['right']['pair']>0 else None for r in gvec]
        gp=np.array([r['delta_novel_pp'] for r in counts])
        samples=np.array([r['novel_bootstrap'] for r in counts])
        res=samples.mean(0)
        pt=float(gp.mean())
        v=list(gp)
        s=stdev(v)
        distance=float(t.ppf(.975,2))*s/math.sqrt(3.)
        family=next(x for x,cs in GROUPS.items() if c in cs)
        attr=[r['proxy_delta'] for r in counts]
        attrs=float(np.mean(attr)) if None not in attr else None
        gr=float(np.mean(geo)) if None not in geo else None
        reasonable=float(np.mean([r['delta_reasonable_pp'] for r in counts]))
        base=dict(seed_pp=v,avg_pp=pt,sd_pp=s,seed_t95=[pt-distance,pt+distance],
            raw95=ci(res),centered95=ci(res-res.mean()+pt),corrected=ci(res,.05/len(GROUPS[family])),
            corrected_centered=ci(res-res.mean()+pt,.05/len(GROUPS[family])), raw_bias=float(res.mean()-pt),
            geometry_ratios=geo,geometry_ratio=gr,proxy_deltas=attr,proxy_delta=attrs,reasonable_diff_pp=reasonable,
            matching_delta_pp=[r['delta_matched_requests_pp'] for r in counts],
            hit_delta_pp=[r['delta_effective_hit_pp'] for r in counts],
            guard_ok=reasonable>=-2 and gr is not None and gr>=.9 and attrs is not None and attrs<=.05)
        comparisons[key]=base
    decisions={}
    for fam,arms in GROUPS.items():
        lines={}
        for a in arms:
            r=comparisons[f'A5-{a}:C2']
            margin={'Replication':3,'Mechanism':2,'Deployment':0}[fam]
            positive=all(q>=0 if fam=='Deployment' else q>0 for q in r['seed_pp'])
            interval=r['corrected'][0]>0 and (fam!='Replication' or r['centered95'][0]>0)
            enough=r['avg_pp']>=margin if margin else r['avg_pp']>0
            if enough and positive and interval and r['guard_ok']:
                status='PASS'
            elif r['corrected'][1]<margin or not r['guard_ok']:
                status='FAIL'
            else:
                status='INCONCLUSIVE'
            lines[a]=dict(status=status,margin=margin,mean_ok=enough,seed_direction_ok=positive,
                interval_ok=interval,quality_ok=r['guard_ok'])
        values=[v['status'] for v in lines.values()]
        decisions[fam]=dict(status='PASS' if all(v=='PASS' for v in values) else
                'FAIL' if any(v=='FAIL' for v in values) else 'INCONCLUSIVE',checks=lines)
    write('metrics/multiseed.json',dict(comparisons=comparisons,decisions=decisions))
    flat=[]
    for panel,p in panels.items():
        for k,s in p['arms'].items():
            arm,dec=k.split(':')
            receipt=read(root(panel)/f'generation_{arm}.json')
            if panel.isdigit():
                sd=int(panel)
                step=0 if arm=='A0' else 2000
            elif panel.startswith('equal'):
                sd=int(panel.split('_')[-1])
                step=read(receipt['spec']['state'])['step']
            else:
                sd=101
                step=int(panel.split('_')[-1])
            props=s['prop_mae']
            n=s['n']
            valid=s['reasonable']
            geo=s['geometry_unmatched'] or {}
            flat.append(dict(panel=panel,seed=sd,step=step,arm=arm,decoder=dec,n=n,syntax=s['syntax'],parsed=s['parse'],
                c2_replay_pass=s['c2'],cif=s['cif'],reasonable=valid,unique=s['unique'],novel=s['novel'],
                uncertified=s['uncertified'],matched_requests=s['matched_requests'],geometry_pair=geo.get('pair'),
                geometry_nearest=geo.get('nearest'),geometry_angle=geo.get('angle'),geometry_clusters=geo.get('clusters'),
                proxy_count=s['property_n'],proxy_mae=props,hit=s['hits'],hit_per_all=s['hits']/n,
                hit_per_proxy=s['hits']/s['property_n'] if s['property_n'] else None,
                hit_per_reasonable=s['hits']/valid if valid else None,
                gpu_s=s['gpu_generation_wall_s'],generation_tokens_per_s=s['output_tokens']/s['gpu_generation_wall_s'],
                gpu_physical_forward=s['gpu_physical_forward'],physical_row_tokens=20*s['gpu_physical_forward'],
                consumed_tokens=s['output_tokens'],mean_token_length=s['output_tokens']/n,
                e2e_wall_s=s['observed_mixed_queue_e2e_s'],e2e_playback_plus_matching_s=s['observed_mixed_queue_e2e_s']+s['matching_plus_accounting_cpu_s'],cpu_s=s['cpu_time_s'],reconstruction_service_s=s['reconstruction_wall_service_s'],
                matcher_cpu_s=s['matching_plus_accounting_cpu_s'],
                novel_per_min_observed=60*s['novel']/s['observed_mixed_queue_e2e_s'],
                unique_per_min_observed=60*s['unique']/s['observed_mixed_queue_e2e_s'],
                entropy=s['trajectory_entropy'],eos_05=s['eos_quantiles'][0] if s['eos_quantiles'] else None,
                eos_50=s['eos_quantiles'][1] if s['eos_quantiles'] else None,
                eos_95=s['eos_quantiles'][2] if s['eos_quantiles'] else None,
                **p['teacher_forced'].get(arm,{})))
    columns=list(dict.fromkeys(k for d in flat for k in d))
    with (H/'reports/P63_experiment_summary.csv').open('w') as out:
        w=csv.DictWriter(out,fieldnames=columns)
        w.writeheader()
        w.writerows(flat)
    return panels,comparisons,decisions,flat


def dynamics():
    table={}
    comp={}
    for sd in TRAIN_SEEDS:
        base=read(ckpt(sd,'A5',0)/'validation.json')
        start={r['group']:r['detail'][1]['nll']<r['detail'][0]['nll'] for r in base}
        fixed={r['group']:r['winner'] for r in read('manifests/fixed_best_train.json')}
        for mark in MILESTONES:
            key=f'{sd}:{mark}'
            per=read(ckpt(sd,'A5',mark)/'mechanism.json')
            probes={'train_probe':per['train_probe'],'validation':read(ckpt(sd,'A5',mark)/'validation.json')}
            for name,rows in probes.items():
                d=np.array([r['detail'][1]['nll']-r['detail'][0]['nll'] for r in rows])
                winner=d<0
                tie=d==0
                base_map=start if name=='validation' else fixed
                frozen=np.array([base_map[r['group']] for r in rows])
                w=np.exp(-np.logaddexp(0,-d))
                e=np.where(w==0,0,w)*np.log(np.maximum(w,np.finfo(float).tiny))
                z=np.where(w==1,0,1-w)*np.log(np.maximum(1-w,np.finfo(float).tiny))
                ess=(w*w+(1-w)**2)**(-1)
                m=np.maximum(w,1-w)
                table[f'{key}:{name}']=dict(n=len(rows),gap=stats_of(d),original=float(np.mean(d>0)),
                    alt=float(np.mean(winner)),tie=float(np.mean(tie)),entropy=float(np.mean(-e-z)),
                    eff_views=float(np.mean(ess)),ess_le_1_01=float(np.mean(ess<=1.01)),
                    winner_gt_090=float(np.mean(m>.90)),winner_gt_099=float(np.mean(m>.99)),
                    winner_gt_0999=float(np.mean(m>.999)),switch_vs_start=float(np.mean(winner!=frozen)))
            comp[key]=per['gradients']
    write('metrics/view_dynamics.json',table)
    write('metrics/gradient_dynamics.json',comp)
    return table,comp


def matched_training():
    plan=read('configs/plan.json')
    records={}
    for sd in TRAIN_SEEDS:
        paired=None
        for a in ARMS[1:]:
            rec=read(f'metrics/train_{sd}_{a}.json')
            fields=['groups','tokens','padded','forward_views']
            visits=[rec['counts'][k] for k in fields]
            assert paired is None or visits==paired
            paired=visits
            with gzip.open(H/f'logs/train_{sd}_{a}.jsonl.gz','rt') as f:
                steps=[json.loads(line) for line in f]
            assert [v['step'] for v in steps]==list(range(1,2001))
            valid={}
            for i in MILESTONES:
                v=read(ckpt(sd,a,i)/'validation.json')
                originals=[r['detail'][0] for r in v]
                alts=[r['detail'][1] for r in v]
                valid[i]={'train_loss':steps[i-1]['loss'] if i else None}
                for role,rows in [('original',originals),('alt',alts)]:
                    q=sum(r['tokens'] for r in rows)
                    valid[i][role]=dict(nll=sum(r['nll'] for r in rows)/q,
                       accuracy=sum(r['correct'] for r in rows)/q,
                       eos=sum(r['eos_hit'] for r in rows)/len(rows),
                       long_ref=sum(r['long_hit'] for r in rows)/max(1,sum(r['long_n'] for r in rows)))
            r=read(rec['equal'])
            rec['validation']=valid
            rec['equal_actual_s']=r['active_s']
            rec['equal_step']=r['step']
            rec['equal_deviation_pct']=100*(r['active_s']/plan['equal_active_s']-1)
            records[f'{sd}:{a}']=rec
    write('metrics/training_comparison.json',records)
    return records


if __name__=='__main__':
    panel_summary()
    dynamics()
    matched_training()
