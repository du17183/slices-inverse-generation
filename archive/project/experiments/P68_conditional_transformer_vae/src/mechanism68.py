"""Decode readouts for posterior/prior alignment and matched latent interventions."""
from collections import defaultdict
from functools import lru_cache
import numpy as np
from scipy.spatial.distance import cdist, pdist
from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher
from p68 import *
from graph65 import graph,equivalent
from geometry38 import metric
from mbr28 import fingerprint
from event43 import G, read_events


def mmd(x,y):
    xy=np.concatenate([x,y])
    bw=float(np.median(pdist(xy,'sqeuclidean')))
    if not bw>0:return 0.,0.
    a,b,c=(np.exp(-k/(2*bw)) for k in (cdist(x,x,'sqeuclidean'),cdist(y,y,'sqeuclidean'),cdist(x,y,'sqeuclidean')))
    n=len(x); m=len(y)
    return float((a.sum()-np.trace(a))/(n*(n-1))+(b.sum()-np.trace(b))/(m*(m-1))-2*c.mean()),bw


def learning():
    val=read(read('manifests/input_lock.json')['data']['val']['path'])
    compositions={}
    from pymatgen.core import Composition
    for r in val:
        counts=Counter(G.itos[e[4][0]] for e in read_events(r['A0']) if e[1]=='NODE')
        compositions[r['group']]=Composition(counts).reduced_formula
    fun=[]
    for a in TRAIN:
        for s in STEPS:
            rr=read(f'checkpoints/{a}/step_{s:04d}/held_validation.json')
            ts=sum(r['tokens'] for r in rr)
            d=dict(arm=a,step=s,n=len(rr),nll_per_token=sum(r['nll'] for r in rr)/ts,
                   nll_seq=float(np.mean([r['nll'] for r in rr])))
            if a in ('A2','A3'):
                d.update({k+'_seq':float(np.mean([r[k] for r in rr]))
                    for k in ('pmean_nll','qmean_nll','psample_nll')})
                q,p=np.array([r['q'] for r in rr]),np.array([r['p'] for r in rr])
                pt=np.array([r['pdraw'] for r in rr])
                qt=np.array([r['qdraw'] for r in rr])
                group=defaultdict(list)
                if a=='A3':
                    ql,pl=np.array([r['ql'] for r in rr]),np.array([r['pl'] for r in rr])
                    sd=np.exp(.5*pl)
                    means=(q-p)/sd
                    ks=np.array([r['kl'] for r in rr])
                    active=means.var(0)
                    distance,band=mmd((qt-p)/sd,(pt-p)/sd)
                    roles=defaultdict(Counter)
                    for r in rr:
                        for k,v in r['sensitivity']['roles'].items(): roles[k].update(v)
                    d.update(ELBO=-float(np.mean(np.array([r['nll'] for r in rr])+ks.sum(1))),
                        kl_mean=float(ks.sum(1).mean()),kl_quantiles=np.quantile(ks.sum(1),[0,.1,.25,.5,.75,.9,1]).tolist(),
                        kl_dim=ks.mean(0).tolist(),active_count=int((active>.01).sum()),active_var=active.tolist(),
                        q_mean_variance=q.var(0).tolist(),p_mean_variance=p.var(0).tolist(),
                        q_variance=np.exp(ql).mean(0).tolist(),p_variance=np.exp(pl).mean(0).tolist(),
                        mmd_squared=distance,mmd_bandwidth_squared=band,
                        js=float(np.mean([r['sensitivity']['js_mean'] for r in rr])),
                        condition_js=float(np.mean([r['sensitivity']['condition_js_mean'] for r in rr])),
                        js_roles={k:dict(n=v['n'],js=v['js_sum']/v['n'],argmax_flip=v['flips']/v['n']) for k,v in roles.items()})
                else:
                    means=q-p
                for i,r in enumerate(rr):group[compositions[r['group']]].append(i)
                clusters=[i for i in group.values() if len(i)>=3]
                rows_=[i for g in clusters for i in g]
                if rows_:
                    g_mean=means[rows_].mean(0)
                    tot=((means[rows_]-g_mean)**2).sum()
                    btw=sum(len(ix)*((means[ix].mean(0)-g_mean)**2).sum() for ix in clusters)
                    d['formula_explained']=dict(n=len(rows_),strata=len(clusters),eta2=float(btw/tot) if tot>0 else None)
            fun.append(d)
    write('latent_analysis/validation_summary.json',fun)
    table('latent_analysis/validation_summary.csv',[{k:v for k,v in x.items() if not isinstance(v,(dict,list))} for x in fun])
    return fun


def cases(name):
    payload=read(f'metrics/cells/{name}_C2.json')
    # Keep immutable marked-up structure refs. Full traces remain in generation/.
    return payload['rows']

@lru_cache(maxsize=512)
def raw(r):
    return read(r) if r else {}

def test_pair(l,r,m):
    a,b=raw(l['source']),raw(r['source'])
    z1,z2=a.get('z'),b.get('z')
    pairs=dict(i=l['i'],left=l['id'],right=r['id'],both_reasonable=l['flags']['reasonable'] and r['flags']['reasonable'],
               left_reasonable=l['flags']['reasonable'],right_reasonable=r['flags']['reasonable'],
               same_formula=l['formula']==r['formula'] if l['formula'] and r['formula'] else None,
               same_tokens=a.get('slices')==b.get('slices') if a and b else None,
               same_seed=a.get('sampling_seed')==b.get('sampling_seed') if a and b else None,
               z_distance=float(np.linalg.norm(np.array(z1)-np.array(z2))) if z1 is not None and z2 is not None else None)
    if pairs['both_reasonable']:
        try:
            g,h=graph(a['slices']),graph(b['slices'])
            pairs['E2']=equivalent(g,h).verdict if g.bucket==h.bucket else 'DISTINCT'
        except Exception as e: pairs['E2_error']=repr(e)
        try:
            s,t=Structure.from_dict(read(l['structure'])),Structure.from_dict(read(r['structure']))
            pairs['E3']='EQUAL' if pairs['same_formula'] and m.fit(s,t) and m.fit(t,s) else 'DISTINCT'
        except Exception as e:pairs['E3_error']=repr(e)
        if l['geometry'] and r['geometry']:
            d,angle=metric([l['geometry']],[r['geometry']])
            pairs['geometry']=float(d[0,0])
            pairs['angle']=float(angle[0,0]) if np.isfinite(angle[0,0]) else None
    return pairs


def diagnostics():
    names=[('A3',a) for a in ('repeated','prior_mean','zero','shuffled','fixed')]
    names.extend([('aligned_prior','posterior_draw'),('condition_low','condition_high')])
    m=StructureMatcher(**MATCH)
    answer={}
    for a,b in names:
        right=cases(b);left=cases(a)[:len(right)]
        if a=='A3' or a=='aligned_prior':
            assert [q['id'] for q in left]==[q['id'] for q in right]
        pp=[test_pair(l,r,m) for l,r in zip(left,right,strict=True)]
        tab=[]
        r0=np.random.default_rng(sid('paired-latent',a,b))
        for idx,q in enumerate(pp):
            tab.append(q|dict(left_condition=left[idx]['target'],right_condition=right[idx]['target'],
                     left_proxy=left[idx]['proxy'],right_proxy=right[idx]['proxy'],system=left[idx]['system'],
                     left_formula=left[idx]['formula'],right_formula=right[idx]['formula']))
        table(f'latent_analysis/{a}_vs_{b}.csv',tab)
        yes=[z for z in pp if z.get('E3') in ('EQUAL','DISTINCT')]
        h=[z['geometry'] for z in pp if 'geometry' in z]
        same=[z['geometry'] for z in pp if z['same_formula'] and 'geometry' in z]
        vals=[r['right_proxy']-r['left_proxy'] for r in tab if r['left_proxy'] is not None and r['right_proxy'] is not None]
        pair=np.array([x['left_reasonable']-x['right_reasonable'] for x in pp],dtype=float)
        grouping=defaultdict(list)
        for j,r in enumerate(left):grouping[r['group']].append(j)
        jj=list(grouping.values())
        delta=[]
        for _ in range(4000):
            chosen=[k for i in r0.integers(0,len(jj),len(jj)) for k in jj[i]]
            delta.append(float(pair[chosen].mean()))
        answer[f'{a}/{b}']=dict(n=len(pp),pair_readout=len(yes),reason_left=sum(z['left_reasonable'] for z in pp),
                reason_right=sum(z['right_reasonable'] for z in pp),reason_delta_ci=np.quantile(delta,[.025,.975]).tolist(),
                e2=Counter(z.get('E2','UNKNOWN') for z in pp if z['both_reasonable']),
                e3=Counter(z['E3'] for z in yes),
                same_formula=sum(z['same_formula'] is True for z in yes),same_tokens=sum(z['same_tokens'] is True for z in pp),
                token_changes_only=sum(z['same_tokens'] is False and z.get('E2')=='EQUAL' for z in pp),
                geom=float(np.mean(h)) if h else None,geom_same_formula=float(np.mean(same)) if same else None,
                proxy_diff=float(np.mean(vals)) if vals else None,proxy_pairs=len(vals),
                proxy_consistent_direction=sum(v>0 for v in vals),pair_z_median=float(np.median([z['z_distance'] for z in pp])))
    inter=cases('interpolation')
    scan=[]
    for i,l in enumerate(inter):
        p=1 if i%5 else 0
        pair=test_pair(inter[i-p],l,m)
        z=raw(l['source'])
        scan.append(dict(panel=i//5,lambda_=(i%5)/4,system=l['system'],target=l['target'],reasonable=l['flags']['reasonable'],
              formula=l['formula'],proxy=l['proxy'],tokens=len(z.get('slices','').split()),status=l['status'],
              match_to_previous=pair.get('E3') if p else None,graph_to_previous=pair.get('E2') if p else None,
              geometry_to_previous=pair.get('geometry') if p else None,cif_sha=l.get('cif_sha')))
    table('latent_analysis/interpolation.csv',scan)
    write('latent_analysis/interventions.json',dict(pairs=answer,interpolation=scan))
    return answer

if __name__=='__main__':
    data=learning()
    if (H/'metrics/matching_receipt.json').exists(): diagnostics()
    print('P68 latent',[(x['step'],x.get('kl_mean'),x.get('active_count'),x.get('js')) for x in data if x['arm']=='A3'])
