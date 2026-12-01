"""Paired proxy metrics, composition-only comparators and within-formula tests."""
from collections import defaultdict,Counter
from itertools import combinations
import warnings
import numpy as np
from pymatgen.core import Composition,Structure
from scipy.stats import pearsonr,spearmanr,kendalltau
from sklearn.ensemble import ExtraTreesRegressor
from p65 import *
from geometry38 import profile, metric

def corr(fn,x,y):
    if len(x)<2 or np.ptp(x)==0 or np.ptp(y)==0: return None
    x=float(fn(x,y).statistic)
    return x if np.isfinite(x) else None

def finite(x):
    return x is not None and np.isfinite(x)

def ci(x):
    return np.quantile(x,[.025,.975]).tolist()

def means(x,key):
    return float(np.mean([r[key] for r in x])) if x else None

def frac(s):
    v=np.zeros(118)
    for e,n in Composition(s).fractional_composition.items(): v[e.Z-1]=n
    return v

def models():
    warnings.filterwarnings('ignore',module='pymatgen')
    raw=[x for x in rows('p0_validation/local_training_and_calibration_manifest.csv') if x['split']=='fit']
    F=np.asarray([frac(x['formula']) for x in raw])
    Y=np.asarray([float(x['target']) for x in raw])
    models=[ExtraTreesRegressor(n_estimators=256,min_samples_leaf=2,random_state=25265,n_jobs=3).fit(v,Y) for v in [F>0,F]]
    def predict(formulas):
        f=np.asarray([frac(s) for s in formulas])
        preds=[m.predict(x) for m,x in zip(models,[f>0,f])]
        naive=[]
        exact=[]
        for j in f:
            diff=np.abs(F-j).sum(1)
            good=diff<1e-10
            exact.append(bool(good.any()))
            indices=np.argsort(diff,kind='stable')[:5]
            naive.append(float(Y[good].mean() if good.any() else Y[indices].mean()))
        return [dict(B0=float(x),B1=float(y),B3=z,train_exact=b) for x,y,z,b in zip(*preds,naive,exact)]
    return predict,F,raw

def perf(x,key):
    ok=[r for r in x if finite(r[key])]
    n=len(ok)
    if not n: return dict(n=0,requested=len(x))
    a=np.array([r['target'] for r in ok]);b=np.array([r[key] for r in ok]); d=b-a
    t=np.sum((a-a.mean())**2)
    return dict(n=n,requested=len(x),mae=float(abs(d).mean()),rmse=float(np.mean(d*d)**.5),
      r2=float(1-np.sum(d*d)/t) if t>0 and n>1 else None,pearson=corr(pearsonr,a,b),spearman=corr(spearmanr,a,b),
      error_p50_p90_p95=np.quantile(abs(d),[.5,.9,.95]).tolist(),bias=float(d.mean()))

def mean_cluster_ci(x,key,cluster):
    if not x: return None
    blocks=defaultdict(list)
    for r in x:blocks[r[cluster]].append(r[key])
    num=np.array([np.sum(v) for v in blocks.values()]); den=np.array([len(v) for v in blocks.values()])
    rng=np.random.default_rng(seed('proxy',key,cluster,len(x)))
    b=rng.integers(len(blocks),size=(4000,len(blocks)))
    return dict(n=len(x),groups=len(blocks),mean=float(num.sum()/den.sum()),ci=ci(num[b].sum(1)/den[b].sum(1)))

def hits(rows,t,half):
    c=Counter()
    for r in rows:
        ref=abs(r['target']-t)<=half
        p=r['value']
        if p is None:
            c['fail']+=1
            c['missed_true_on_failure']+=int(ref)
            continue
        flag=abs(p-t)<=half
        c['tp' if flag and ref else 'fp' if flag else 'fn' if ref else 'tn']+=1
    tp,fp,fn=c['tp'],c['fp'],c['fn']+c['missed_true_on_failure']
    n=len(rows)
    return dict(c)|dict(n=n,target=t,half=half,pred_hit=(tp+fp)/n,true_hit=(tp+fn)/n,
        precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,
        f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
        boundary_predicted=sum(finite(r['value']) and abs(abs(r['value']-t)-half)<=.1 for r in rows),
        boundary_flip=sum(finite(r['value']) and abs(abs(r['value']-t)-half)<=.1
                          and ((abs(r['value']-t)<=half)!=(abs(r['target']-t)<=half)) for r in rows))

def within(r,source,geometry,fingerprints):
    groups=defaultdict(list)
    for x in r:
        if x['source']==source and finite(x['value']): groups[x['formula']].append(x)
    rows=[]
    for f,arr in groups.items():
        if len(arr)<2: continue
        tgt=np.array([x['target'] for x in arr]); val=np.array([x['value'] for x in arr])
        candidates=[]
        fps=[x for x in arr if x['group'] in fingerprints]
        structures={x['group']:i for i,x in enumerate(fps)}
        distances=metric([fingerprints[x['group']] for x in fps]) if fps else None
        for x,y in combinations(arr,2):
            distance_rdf=distance_angle=None
            if x['group'] in structures and y['group'] in structures:
                ij=(structures[x['group']],structures[y['group']])
                distance_rdf=float(distances[0][ij])
                v=float(distances[1][ij])
                distance_angle=v if np.isfinite(v) else None
            d=x['target']-y['target']
            p=x['value']-y['value']
            candidates.append(dict(formula=f,d=d,p=p,first=x['group'],second=y['group'],rdf=distance_rdf,angle=distance_angle,
               vol=abs(geometry[x['group']][0]-geometry[y['group']][0]) if x['group'] in geometry and y['group'] in geometry else None,
               gap=abs(geometry[x['group']][1]-geometry[y['group']][1]) if x['group'] in geometry and y['group'] in geometry else None))
        rows.append(dict(formula=f,n=len(arr),span=float(np.ptp(tgt)),pairs=candidates,
                         tau=corr(kendalltau,tgt,val),spearman=corr(spearmanr,tgt,val),
                         P0_center_mae=float(np.mean(abs((val-val.mean())-(tgt-tgt.mean())))),
                         B1_center_mae=float(np.mean(abs(tgt-tgt.mean())))))
    out={}
    for thr in (.0,.01,.05,.10):
        by=[]
        for rr in rows:
            chosen=[u for u in rr['pairs'] if abs(u['d'])>thr]
            if chosen: by.append((rr,chosen))
        if not by: out[str(thr)]=dict(n_groups=0,n_pairs=0);continue
        flat=[u for _,s in by for u in s]
        vals=[dict(formula=rr['formula'],rate=float(np.mean([.5 if u['p']==0 else float(u['p']*u['d']>0) for u in arr]))) for rr,arr in by]
        g=[u for u in flat if u['vol'] is not None]
        g0=[u for u in flat if u['rdf'] is not None]
        g1=[u for u in flat if u['angle'] is not None]
        out[str(thr)]=dict(n_groups=len(by),n_pairs=len(flat),ranking=mean_cluster_ci(vals,'rate','formula'),
          group_mae={k:means([rr for rr,_ in by],k) for k in ('P0_center_mae','B1_center_mae')},
          tau=means([rr for rr,_ in by if rr['tau'] is not None],'tau'),
          spearman=means([rr for rr,_ in by if rr['spearman'] is not None],'spearman'),
          pair_abs_gap_error=float(np.mean([abs(u['p']-u['d']) for u in flat])),
          composition_only_abs_gap_error=float(np.mean([abs(u['d']) for u in flat])),
          radial_composite_spearman_pred=corr(spearmanr,[u['rdf'] for u in g0],[abs(u['p']) for u in g0]),
          radial_composite_spearman_label=corr(spearmanr,[u['rdf'] for u in g0],[abs(u['d']) for u in g0]),
          angular_spearman_pred=corr(spearmanr,[u['angle'] for u in g1],[abs(u['p']) for u in g1]),
          angular_spearman_label=corr(spearmanr,[u['angle'] for u in g1],[abs(u['d']) for u in g1]),
          volume_distance_spearman_pred=corr(spearmanr,[u['vol'] for u in g],[abs(u['p']) for u in g]),
          volume_distance_spearman_label=corr(spearmanr,[u['vol'] for u in g],[abs(u['d']) for u in g]),
          neighbor_min_difference_spearman_pred=corr(spearmanr,[u['gap'] for u in g],[abs(u['p']) for u in g]),
          neighbor_min_difference_spearman_label=corr(spearmanr,[u['gap'] for u in g],[abs(u['d']) for u in g]))
    return out,rows

def main():
    cpu()
    predict,F,train=models()
    train_sys={tuple(np.flatnonzero(f)) for f in F}
    common=(F>0).mean(0)>=.01
    data=read('p0_validation/predictions.json')
    panels=defaultdict(list)
    archives={r['Group_ID']:r['CIF'] for r in rows(CA)}
    for r,p in zip(data,predict([x['formula'] for x in data]),strict=True):
        r.update(p)
        f=frac(r['formula'])
        r['chemical_seen']=tuple(np.flatnonzero(f)) in train_sys
        r['rare']=bool(np.any((f>0)&~common))
        r['size_bin']='1–5' if r['natoms']<=5 else '6–10' if r['natoms']<=10 else '11–20' if r['natoms']<=20 else '>20'
        r['energy_bin']='<−1.5' if r['target']< -1.5 else '−1.5 至 −0.5' if r['target']<-.5 else '≥−0.5'
        if r['value'] is not None: r['B1_minus_P0']=abs(r['B1']-r['target'])-abs(r['value']-r['target'])
        panels[r['source']].append(r)
    src_cache={}
    geometry={}; fprints={}
    for x in data:
        if x['source'].startswith('official'):
            path=x['cif_source']
            if path not in src_cache: src_cache[path]=rows(path)
            cif=src_cache[path][int(x['source_row'])]['cif']
        else:
            cif=archives[x['group']]
        try:
            s=Structure.from_str(cif,fmt='cif')
            dd=s.distance_matrix
            np.fill_diagonal(dd,np.inf)
            val=float(dd.min()) if len(s)>1 else float(min(s.lattice.abc))
            geometry[x['group']]=(s.volume/len(s),val)
            if 'same_formula_diagnostic' in x['source'] or x['source'].startswith('official'):
                fprints[x['group']]=profile(s)
        except Exception as ex:
            x['geometry_error']=repr(ex)
    calibration=[abs(float(x['value'])-float(x['target'])) for x in rows(P28/'data/proxy_P0_CPU_predictions.csv')
                 if x['cohort']=='calibration' and x['value']]
    rad={str(q):float(sorted(calibration)[min(len(calibration)-1,int(np.ceil((len(calibration)+1)*q))-1)]) for q in (.5,.8,.9)}
    groups={}; hit={}; win={}; pairrows=[]; split=[]
    for p,x in panels.items():
        ok=[v for v in x if v['value'] is not None]
        groups[p]=dict(models={k:perf(x,k) for k in ('B0','B1','value','B3')},
          structure_gain=mean_cluster_ci(ok,'B1_minus_P0','formula' if p.startswith('official') else 'group'),
          coverage={q:float(np.mean([abs(v['value']-v['target'])<=k for v in ok])) for q,k in rad.items()})
        for key in ['chemical_seen','rare','size_bin','energy_bin','system']:
            for tag in sorted({str(v.get(key)) for v in x}):
                block=[v for v in x if str(v.get(key))==tag]
                split.append(dict(panel=p,dimension=key,stratum=tag,**perf(block,'value')))
        hit[p]=[hits(x,t,h) for t in (-1.35,-1.,-.65) for h in (.15,.25,.35,.50)]
        win[p],pairs=within(data,p,geometry,fprints)
        for q in pairs:
            for v in q['pairs']:pairrows.append(dict(panel=p,**v))
    table('p0_validation/proxy_subgroups.csv',split)
    table('p0_validation/same_composition_pairs.csv',pairrows)
    table('p0_validation/proxy_and_baselines.csv',data)
    write('p0_validation/proxy_summary.json',dict(performance=groups,conformal_n=len(calibration),conformal_radius=rad,
        evaluation=hit,within=win,model_fit_n=len(train),structures_with_geom=len(geometry)))
    print('Proxy summaries completed',list(panels),flush=True)

if __name__=='__main__': main()
