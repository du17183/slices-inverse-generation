"""Paired request-group inference, sharing an evaluated pool across all selectors."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import isfinite
import numpy as np
from p69 import *
from statsbase69 import bootstrap,classes,rates,interval,prepare_distance,row_means,equal_global,strata
from geometry38 import metric
from analyze62 import geom_metrics
from rank69 import CandidateBank,METHODS

BANK=None
LAM=None
GAMMA=None


def round_methods(active_slots):
    return np.stack([BANK.choose(m,slots=active_slots,lam=LAM,gamma=GAMMA)[0] for m in METHODS])


def pair_delta(a,b):
    vals=a-b
    if not len(vals): return {}
    y=vals[1:]; m=np.isfinite(y)
    if not m.any():return dict(delta=float(vals[0]) if np.isfinite(vals[0]) else None,raw95=None,centered95=None)
    return dict(delta=float(vals[0]) if np.isfinite(vals[0]) else None,
                raw95=interval(y[m]),centered95=interval(y[m]-y[m].mean()+vals[0]),usable=int(m.sum()))


def bundles(cell,catalog,point,reps,name,cost=None):
    x=cell['rows']
    keep=np.flatnonzero(reps[0]); good=[x[i] for i in keep]
    ref=list(point)
    valid=[q for q in ref if q['proxy'] is not None]
    goals=defaultdict(list)
    for p in valid:
        goals[f"{p['system']}:{p['formula']}"].append(p)
    counts={k:int(v[0]) for k,v in catalog.items()}
    t=cell['timing']
    gpu=sum(y['wall_complete_s'] for y in t)
    worker=sum(q['worker_s'] for q in x)
    worker_cpu=sum(q['cpu_s'] for q in x)
    geo=geom_metrics([r['geometry'] for r in good if r['geometry'] is not None])
    serving=gpu+worker/36+cell['seconds']
    expo=dict(gpu_active_s=sum(p.get('device_span_s',0) for p in t),gpu_wall_s=gpu,workers_cpu_s=worker_cpu,
              worker_wall_s=worker,matcher_s=cell['seconds'],selection_s=0,service_s=serving,
              batch_forwards=sum(y['physical_steps'] for y in t),
              model_row_steps=sum(y['calculated_row_tokens'] for y in t),
              raw_request_count=len(x),raw_tokens=sum(q['token_count'] for q in x),
              device_tokens=sum(q.get('raw_visible_tokens',0) for q in t))
    if cost:expo.update(cost)
    n=counts['requests']
    return dict(arm=name,decoder=cell['cell']['decoder'],**counts,defined_requests=n,
          geometry=geo,strict_formula_counts=Counter(r['formula'] for r in good),
          p0_coverage=len(valid),p0_mae=float(np.mean([abs(r['proxy']-r['target']) for r in valid])) if valid else None,
          p0_quantiles=np.quantile([r['proxy'] for r in valid],[0,.1,.5,.9,1]).tolist() if valid else [],
          proxy_by_system_formula={k:dict(n=len(v),hits=sum(q['hit'] for q in v),
             mae=float(np.mean([abs(q['proxy']-q['target']) for q in v]))) for k,v in goals.items()},
          e2_known=sum(q['graph_rep'] is not None for q in ref),
          e2_classes=len({q['graph_rep'] for q in ref if q['graph_rep'] is not None}),
          e2_unresolved=sum(q['graph_unknown'] for q in ref),
          matcher_failed=sum('matcher_error' in q for q in ref),
          unique_per_min=60*counts['unique']/expo['service_s'] if expo['service_s'] else None,
          strict_per_min=60*counts['strict']/expo['service_s'] if expo['service_s'] else None,
          strict_gpu_h=3600*counts['strict']/expo['gpu_active_s'] if expo['gpu_active_s'] else None,
          costs=expo,selected_ids=[q['id'] for q in ref],statuses=Counter(q['status'] for q in ref))


def independent(cell):
    rr=cell['rows']
    w,ix=bootstrap(sid('test','slot-groups'),rr)
    n,b=classes(rr,w,ix)
    return (bundles(cell,n,rr,b,cell['cell']['arm']),dict(n=n,reps=b,rows=rr))


def first500(pool,n):
    # The first draw uses the same 500 requests and seeds as A0/K2.
    cp=pool.copy()
    cp['rows']=pool['rows'][:n]
    cp['timing']=pool['timing'][:n//GBATCH]
    cp['cell']=pool['cell']|{'arm':'A1','n':n}
    cp['seconds']=pool['seconds']*n/len(pool['rows'])
    return cp


def selected_classes(rows_,selected,w,lookups):
    n=len(w)
    p=len(rows_)
    chosen=np.zeros((n,p),dtype=bool)
    ids=np.where(selected>=0)
    chosen[ids[0],selected[ids]]=True
    seen=np.zeros_like(chosen)
    assoc=[[] for _ in rows_]
    for i,r in enumerate(rows_):
        for j in r['assoc']:
            assoc[j].append(i);assoc[i].append(j)
    available=chosen.copy()
    counts={k:np.zeros(n,dtype=int) for k in ('strict','expanded','old','joint')}
    hits=np.array([r['hit'] for r in rows_],dtype=bool)
    for i in sorted(range(p),key=lambda j:(rows_[j]['slot'],rows_[j]['draw'])):
        if not available[:,i].any():continue
        current=available[:,i].copy()
        seen[:,i]=current
        targets=[i,*assoc[i]]
        for k in ('strict','expanded','old'):
            if rows_[i]['novel'][k]:counts[k]+=current
        if rows_[i]['novel']['strict']:
            counts['joint']+=(available[:,targets]&hits[targets]&current[:,None]).any(1)
        available[:,targets]&=~current[:,None]
    ix=np.asarray([lookups[r['slot']] for r in rows_])
    wi=w[:,ix]*chosen
    for k in ('reasonable','parse_ok','full_reconstruction','syntax_valid','c2_replay_pass'):
        counts[k]=(wi*np.array([q['flags'][k] for q in rows_])).sum(1)
    counts.update(unique=seen.sum(1),hit=(wi*hits).sum(1),requests=w[:,lookups].sum(1))
    return counts,seen


def prep_rank():
    p=read('manifests/formal_execution.json')
    dev=read('metrics/cells/DEV_C2.json')
    bank=CandidateBank(dev['rows'],64,'development')
    audits=[]
    base=None
    for v in (.5,1.,2.):audits.extend(bank.kernel(v,save=True))
    pick=[]
    w=np.ones((1,4),dtype=int)
    ix=np.arange(64)//20
    for method,parameter in [('R1',1.),*[('R2',x) for x in (.25,.5,.75)],*[('R3',x) for x in (.5,1.,2.)]]:
        chosen,_=bank.choose(method,lam=parameter,gamma=parameter if method=='R3' else 1.)
        counts,reps=selected_classes(dev['rows'],chosen[None,:],w,ix)
        records=[z['geometry'] for i,z in enumerate(dev['rows']) if reps[0,i]]
        geometry=geom_metrics(records)
        pick.append(dict(method=method,hp=parameter,counts={k:int(v[0]) for k,v in counts.items()},
                         geometric_distance=geometry['pair'] if geometry else None))
    base=pick[0]['counts']['strict']/64
    def winner(method):
        candidates=[c for c in pick if c['method']==method and c['counts']['strict']/64>=base-.02
                    and c['geometric_distance'] is not None]
        return max(candidates,key=lambda z:(z['geometric_distance'],z['counts']['strict'],-z['hp'])) if candidates else None
    settings=dict(mmr=winner('R2'),dpp=winner('R3'),dev_results=pick)
    settings['lambda_q']=settings['mmr']['hp'] if settings['mmr'] else .5
    settings['gamma']=settings['dpp']['hp'] if settings['dpp'] else 1.
    settings['dev_cell_sha']=sha(H/'metrics/cells/DEV_C2.json')
    write('manifests/reranking_selection_lock.json',settings)
    write('reranking/development_psd.json',audits)
    return settings


def run_pool(cell,n,settings):
    global BANK,LAM,GAMMA
    BANK=CandidateBank(cell['rows'],n,'formal')
    LAM=settings['lambda_q']; GAMMA=settings['gamma']
    write('reranking/formal_psd.json',BANK.kernel(GAMMA,save=True))
    per_slot=[dict(slot=j,eligible=int(sum(j in g['options'] for g in BANK.groups.values())),accepted_after_filter=0) for j in range(n)]
    for g in BANK.groups.values():
        for j,v in g['options'].items():per_slot[j]['accepted_after_filter']=len(v)
    table('candidate_pool/slot_coverage.csv',per_slot)
    w,ix=bootstrap(sid('test','slot-groups'),cell['rows'][:n])
    active=w[:,ix]>0
    index=[]
    point=[]
    for m in METHODS:
        at=time.monotonic()
        chosen,trace=BANK.choose(m,lam=LAM,gamma=GAMMA,evidence=True)
        index.append(chosen)
        elapsed=time.monotonic()-at
        point.append(elapsed)
        write(f'reranking/{m}.json',dict(selected=chosen.tolist(),trace=trace,selection_s=elapsed,
                                    strict_same_slot=True,empty_slots=np.where(chosen<0)[0].tolist()))
    now=time.monotonic()
    with ProcessPoolExecutor(max_workers=14) as pool:
        draws=np.stack(list(pool.map(round_methods,active[1:],chunksize=16)),axis=1)
    print('P69 per-draw selectors recomputed',draws.shape,round(time.monotonic()-now,1),flush=True)
    np.savez_compressed(H/'metrics/pool_bootstrap_selection.npz',selectors=draws,request_weights=w,methods=METHODS)
    out=[]
    objs={}
    for j,m in enumerate(METHODS):
        tape=np.concatenate((index[j][None,:],draws[j]),axis=0)
        counts,reps=selected_classes(cell['rows'],tape,w,ix)
        pointrows=[cell['rows'][i] for i in index[j] if i>=0]
        data=bundles(cell,counts,pointrows,reps,m,dict(selection_s=point[j],
                service_s=sum(t['wall_complete_s'] for t in cell['timing'])+sum(r['worker_s'] for r in cell['rows'])/36+
                        cell['seconds']+point[j]))
        out.append(data)
        objs[m]=dict(n=counts,reps=reps,rows=cell['rows'])
    write('candidate_pool/admission.json',dict(exclusions=BANK.excluded,slots=n,
            filled=sum(x['accepted_after_filter']>0 for x in per_slot),
            four_usable=sum(x['accepted_after_filter']==4 for x in per_slot)))
    return out,objs


def geometries(obj):
    if 'global' not in obj:
        _,mat,as_ = prepare_distance(obj['rows'],obj['reps'])
        obj['global']=row_means(mat,as_)
    return obj['global']


def compare(a,b,case):
    ar,br=rates(a['n']),rates(b['n'])
    out={k:pair_delta(100*ar[k],100*br[k]) for k in ('unique','strict','expanded','reasonable','hit')}
    out['geometry']=pair_delta(geometries(a),geometries(b))
    eq=equal_global((a['rows'],a['reps'][0]),(b['rows'],b['reps'][0]),np.random.default_rng(sid('geometry',case)))
    out['equal_global']=eq
    exact=strata(a['rows'],a['reps'],b['rows'],b['reps'])
    out['exact_composition']=exact
    same_condition=[]
    for sys in SYSTEMS:
        ra=[i for i,p in enumerate(a['rows']) if p['system']==sys]
        rb=[i for i,p in enumerate(b['rows']) if p['system']==sys]
        g=equal_global(([a['rows'][i] for i in ra],a['reps'][0,ra]),
                       ([b['rows'][i] for i in rb],b['reps'][0,rb]),np.random.default_rng(sid('geometry',case,sys)))
        same_condition.append(dict(condition=sys,**g))
    out['same_condition_equal_n']=same_condition
    return out


def count_strings(out):
    sources={}
    for q in out:
        name,dec=q['arm'],q['decoder']
        src='POOL' if name in METHODS or (name,dec)==('A1','C2') else name
        k=(src,dec)
        if k not in sources:
            tapes={}
            for path in sorted((H/f'generation/{src}/{dec}').glob('block_[0-9][0-9][0-9].json')):
                for row in read(path)['records']:
                    if row.get('slices'):tapes[row['request_id']]=row['slices']
            sources[k]=tapes
        info=sources[k]
        found=[info[i] for i in q['selected_ids'] if i in info]
        q.update(slices_available=len(found),raw_slices_unique=len(set(found)))


def main():
    n=read('manifests/formal_execution.json')['slots']
    cell=lambda p:read(f'metrics/cells/{p}.json')
    # The development lock is generated before loading the formal cells.
    settings=prep_rank()
    pool=cell('POOL_C2')
    out=[]
    objs={}
    for arm,dec in [('POOL','C2'),('A0','C2'),('A0','C0'),('A1','C2'),('A1','C0'),('K2','C2'),('DBS','C2')]:
        actual=first500(pool,n) if (arm,dec)==('A1','C2') else cell(arm+'_'+dec)
        s,o=independent(actual)
        out.append(s)
        objs[(arm,dec)]=o
    z,picked=run_pool(pool,n,settings)
    out+=z
    for m,x in picked.items():objs[(m,'C2')]=x
    cs={}
    for a,d,b,e in [('A0','C2','A0','C0'),('A1','C2','A1','C0'),('A1','C2','A0','C2'),('K2','C2','A1','C2'),('DBS','C2','A1','C2'),
                    *[(m,'C2','R0','C2') for m in METHODS if m!='R0'],
                    *[(m,'C2','R1','C2') for m in ('R2','R3','R4')],('R3','C2','R2','C2'),('R4','C2','R2','C2'),
                    *[(m,'C2','A1','C2') for m in METHODS]]:
        k=f'{a}/{d}−{b}/{e}'
        print('paired',k,flush=True)
        cs[k]=compare(objs[(a,d)],objs[(b,e)],k)
    count_strings(out)
    write('metrics/statistics.json',dict(summary=out,contrasts=cs,n_slots=n,B=4000,selection=settings,
                request_group_bootstrap='shared 20-slot blocks with all independent draw streams',
                online_status='STOP_CPU_GATE'))
    print('verified counterparts',len(cs),flush=True)

if __name__=='__main__':main()
