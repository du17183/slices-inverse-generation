"""Fixed-structure rarefaction and paired request-group resampling on frozen P71."""
from collections import Counter,defaultdict
from functools import lru_cache
import math
import time

import numpy as np
from common72 import *

MODES=('random','request_group','condition','nodes')
METRICS=('composition','E2','E3','strict_E2','old_E2','expanded_E2','unknown_E2',
         'strict_E3','expanded_E3','unknown_E3','rare_composition',
         'H_comp','H_E2','H_E3','eff_comp','eff_E2','eff_E3','top10_comp','HHI_comp',
         'top10_E2','top20_E2','max_E2','HHI_E2','gini_E2','singleton_E2',
         'rare_families','families','H_families','eff_families','pair','nearest')

def stats(v):
    x=np.asarray(v,dtype=float)
    if not len(x):return dict(mean=None,low=None,high=None,n=0)
    return dict(mean=float(x.mean()),low=float(np.quantile(x,.025)),
                high=float(np.quantile(x,.975)),n=len(x))

def counts(v):
    x=np.sort(np.bincount(v))
    x=x[x>0]
    p=x/x.sum()
    h=float(EMAIL_REDACTED(p))
    return len(x),h,math.exp(h),p

def code(v):
    _,r=np.unique(v,return_inverse=True)
    return r

class Data:
    def __init__(self):
        self.rows=read('structure_identity/natural_catalogue.json')
        self.inventory=read('structure_identity/arms.json')
        self.ref={x['E2']:x for x in read('periodic_graph/reference_E2_witnesses.json')}
        self.feat=read('periodic_graph/native_graph_features.json')
        self.trace=rows('structure_identity/request_lineage.csv')
        self.classification=rows(P71/'periodic_graph/C2_addition_classification.csv')
        with np.load(H/'geometry/natural_distances.npz',allow_pickle=False) as p:
            self.matrix=p['E3']
            self.one_way=p['one_way']
            self.d=p['distance']
        self.conflicts=[set(np.flatnonzero(z)) for z in self.matrix]
        self.formula=[x['formula'] for x in self.rows]
        self.comp=code(self.formula)
        self.graph_ids=np.asarray([x['E2_group'] for x in self.rows])
        self.e2=code(self.graph_ids)
        self.e3=np.arange(len(self.rows),dtype=int)
        self.family=code([x['family'] for x in self.feat])
        self.rare_family=np.asarray([x['rare_family'] for x in self.feat])
        train=Counter(x['formula'] for x in rows(P70/'manifests/reference_library.csv') if x['collection']=='supervised')
        self.rare_comp=np.asarray([train[x]==1 for x in self.formula])
        ss=[self.ref[i] for i in self.graph_ids]
        self.strict_e2=np.asarray([x['supervised']['status']=='NOT_FOUND' for x in ss])
        self.expand_e2=np.asarray([all(x[k]['status']=='NOT_FOUND' for k in ('supervised','external')) for x in ss])
        self.unknown_e2=np.asarray([x['supervised']['status']=='UNKNOWN' for x in ss])
        self.strict_e3=np.asarray([not r['matches']['supervised'] and not r['ref_unknown']['supervised'] for r in self.rows])
        self.expand_e3=np.asarray([not any(r['matches'].values()) and not any(r['ref_unknown'].values()) for r in self.rows])
        self.unknown_e3=np.asarray([not r['matches']['supervised'] and bool(r['ref_unknown']['supervised']) for r in self.rows])
        self.scopes=('all_observed_C0','same_task_condition_system_nodes')
        self.source_codes=self.membership()
        assert all(x['index']==i for i,x in enumerate(self.feat))

    def unique(self,ids):
        seen=set()
        for i in sorted(set(ids)):
            if not self.conflicts[i]&seen:seen.add(i)
        return np.asarray(sorted(seen),dtype=int)

    def metrics(self,ix,geometry=True):
        ix=np.asarray(ix,dtype=int)
        c,h,ef,p=counts(self.comp[ix])
        k,g,eg,u=counts(self.e2[ix])
        n=len(ix)
        u3,h3,e3,p3=counts(self.e3[ix])
        fam,hf,eff,_=counts(self.family[ix])
        o=dict(composition=c,E2=k,E3=u3,
             strict_E2=int(len(set(self.e2[ix[self.strict_e2[ix]]]))),
             old_E2=int(len(set(self.e2[ix[self.strict_e2[ix]]]))),
             expanded_E2=int(len(set(self.e2[ix[self.expand_e2[ix]]]))),
             unknown_E2=int(len(set(self.e2[ix[self.unknown_e2[ix]]]))),
             strict_E3=int(sum(self.strict_e3[ix])),expanded_E3=int(sum(self.expand_e3[ix])),
             unknown_E3=int(sum(self.unknown_e3[ix])),
             rare_composition=int(len(set(self.comp[ix[self.rare_comp[ix]]]))),
             H_comp=h,H_E2=g,H_E3=h3,eff_comp=ef,eff_E2=eg,eff_E3=e3,
             top10_comp=float(p[-10:].sum()),HHI_comp=float(p@p),
             top10_E2=float(u[-10:].sum()),top20_E2=float(u[-20:].sum()),max_E2=float(u[-1]),
             HHI_E2=float(u@u),gini_E2=float(2*np.arange(1,len(u)+1)@u/len(u)-(len(u)+1)/len(u)),
             singleton_E2=float((u*n<=1.000001).mean()),rare_families=int(len(set(self.family[ix[self.rare_family[ix]]]))),
             families=fam,H_families=hf,eff_families=eff)
        if geometry:
            d=self.d[np.ix_(ix,ix)]
            o['pair']=float(d.sum(dtype=np.float64)/(n*(n-1))) if n>1 else None
            np.fill_diagonal(d,np.inf)
            o['nearest']=float(d.min(1).mean()) if n>1 else None
        return o

    def membership(self):
        inv=self.inventory
        c0=inv['C0']['reasonable']
        c2=inv['C2']['unique']
        by_formula=defaultdict(list)
        by_strict=defaultdict(list)
        for i in c0:
            r=self.rows[i]
            by_formula[r['formula']].append(i)
            by_strict[(*groupkey(r),r['formula'],r['n_nodes'],r['primitive_sites'])].append(i)
        out={}
        for i in c2:
            r=self.rows[i]
            vals=(by_formula[r['formula']],
                  by_strict[(*groupkey(r),r['formula'],r['n_nodes'],r['primitive_sites'])])
            for scope,fish in zip(self.scopes,vals,strict=True):
                same=[j for j in fish if self.graph_ids[i]==self.graph_ids[j]]
                positive=any(self.matrix[i,j]==1 for j in fish)
                unknown=any(self.matrix[i,j]<0 or self.one_way[i,j] for j in fish)
                if positive:k='C0_E3_MATCH'
                elif unknown:k='E3_UNRESOLVED'
                elif not fish:k='COMPOSITION_UNSEEN_IN_C0'
                elif not same:k='NEW_E2_GIVEN_COMPOSITION'
                else:k='SAME_E2_DIFFERENT_E3'
                out[i,scope]=k
        return out

    def subtables(self):
        groups=defaultdict(dict)
        for mode in MODES[1:]:
            for arm in ARMS:
                d=defaultdict(list)
                for i in self.inventory[arm]['unique']:
                    r=self.rows[i]
                    if mode=='request_group':key=r['group']
                    elif mode=='condition':key=json.dumps(groupkey(r),separators=(',',':'))
                    else:key=['1-6','7-12','13-20','21+'][int(np.searchsorted([6,12,20],r['n_nodes'],side='left'))]
                    d[key].append(i)
                groups[mode][arm]=dict(d)
        return groups

def quotas(left,right,b):
    keys=sorted(set(left)&set(right))
    cap=np.asarray([min(len(left[k]),len(right[k])) for k in keys],int)
    if cap.sum()<b:return None, int(cap.sum())
    want=b*np.asarray([len(left[k]) for k in keys],float)/sum(map(len,left.values()))
    n=np.minimum(want.astype(int),cap)
    while n.sum()<b:
        i=max(np.flatnonzero(n<cap),key=lambda i:(want[i]-n[i],-i))
        n[i]+=1
    chosen=[(k,int(v),float(w),int(c)) for k,v,w,c in zip(keys,n,want,cap,strict=True)]
    return chosen,int(cap.sum())

def fixed(d):
    data=[]
    memberships=[]
    protocols=[]
    by=d.subtables()
    bcap={}
    for mode in MODES:
        for b in BUDGETS:
            alloc=None
            if mode!='random':
                left,right=[by[mode][a] for a in ARMS]
                alloc,cap=quotas(left,right,b)
                bcap[mode]=cap
                if alloc is None:
                    protocols.append(dict(mode=mode,B=b,capacity=cap,status='NOT AVAILABLE'))
                    continue
                protocols.append(dict(mode=mode,B=b,capacity=cap,status='COMPLETE',plan=alloc))
            else:
                protocols.append(dict(mode=mode,B=b,capacity=492,status='COMPLETE'))
            rng=rng_for('finite',mode,b)
            geom=mode=='random'
            base=None
            fixed0=mode=='random' and b==len(d.inventory['C0']['unique'])
            if fixed0:base=d.metrics(d.inventory['C0']['unique'],geometry=geom)
            for rep in range(N):
                scope={}
                for a in ARMS:
                    if alloc is None:i=rng.choice(d.inventory[a]['unique'],b,replace=False)
                    else:i=np.concatenate([rng.choice(by[mode][a][k],v,replace=False)
                                             for k,v,_,_ in alloc if v])
                    assert len(i)==b
                    v=base if base is not None and a=='C0' else d.metrics(i,geometry=geom)
                    scope[a]=v
                    data.append(dict(mode=mode,B=b,rep=rep,arm=a,**v))
                    if a=='C2':
                        for s in d.scopes:
                            cnt=Counter(d.source_codes[k,s] for k in i)
                            memberships.append(dict(mode=mode,B=b,rep=rep,scope=s,**cnt))
                data.append(dict(mode=mode,B=b,rep=rep,arm='C2-C0',**{k:scope['C2'][k]-scope['C0'][k] for k in scope['C0']}))
            print('P72 finite draws',mode,b,N,flush=True)
    table('fixed_budget/finite_population_draws.csv',data)
    table('fixed_budget/addition_source_draws.csv',memberships)
    write('fixed_budget/quotas.json',protocols)
    totals=[]
    grouped=defaultdict(list)
    for r in data:grouped[r['mode'],r['B'],r['arm']].append(r)
    for (m,b,a),v in grouped.items():
        totals.append(dict(mode=m,B=b,arm=a,metrics={k:stats([r[k] for r in v]) for k in METRICS if k in v[0]}))
    write('fixed_budget/summary.json',totals)
    table('fixed_budget/coverage_curves.csv',[
         dict(mode=m['mode'],B=m['B'],arm=m['arm'],metric=k,**y) for m in totals for k,y in m['metrics'].items()])
    src=[]
    groups=defaultdict(list)
    for r in memberships:groups[r['mode'],r['B'],r['scope']].append(r)
    for (mode,b,s),y in groups.items():
        keys=sorted({k for v in y for k in v if k not in ['mode','B','scope','rep']})
        src.append(dict(mode=mode,B=b,scope=s,summary={k:stats([x.get(k,0) for x in y]) for k in keys}))
    write('fixed_budget/sources_summary.json',src)

def bootstrap(d):
    raw=defaultdict(list)
    geometry=defaultdict(list)
    strata=defaultdict(set)
    for r in d.trace:
        raw[r['arm'],r['group']].append(r)
        strata[r['task'],r['seed']].add(r['group'])
    for i,r in enumerate(d.rows):
        geometry[r['arm'],r['group']].append(i)
    st=[sorted(q) for k,q in sorted(strata.items())]
    count={key:(len(v),sum(x['reasonable']=='True' for x in v)) for key,v in raw.items()}
    rng=rng_for('request_groups')
    request=[]
    budget=[]
    cov=[]
    vals=['composition','E2','E3','strict_E2','strict_E3','expanded_E2','expanded_E3','H_comp','eff_comp','H_E2','eff_E2']
    for rep in range(N):
        groups=[str(g) for s in st for g in rng.choice(s,len(s),replace=True)]
        keep=set(groups)
        x={a:d.unique([i for g in keep for i in geometry[a,g]]) for a in ARMS}
        w={}
        for a in ARMS:
            v=d.metrics(x[a],geometry=False)
            k=[count[a,q] for q in groups]
            n=sum(z[0] for z in k)
            q=sum(z[1] for z in k)
            w[a]=dict(v,reasonable=q,rate=q/n,requests=n)
        request.append(dict(rep=rep,**{k:w['C2'][k]-w['C0'][k] for k in ['reasonable','rate','requests',*vals]}))
        cap=min(map(len,x.values()))
        cov.append(dict(rep=rep,C0=len(x['C0']),C2=len(x['C2']),common=cap,drawn_groups=groups))
        for b in (*BUDGETS,0):
            if b and cap<b:continue
            n=b or cap
            v={a:d.metrics(rng.choice(x[a],n,replace=False),geometry=False) for a in ARMS}
            budget.append(dict(rep=rep,B=b,real_B=n,**{k:v['C2'][k]-v['C0'][k] for k in vals}))
    table('statistics/paired_request_bootstrap.csv',request)
    table('statistics/paired_budget_bootstrap.csv',budget)
    write('statistics/request_group_draws.json',cov)
    full={a:d.metrics(d.inventory[a]['unique']) for a in ARMS}
    for a in ARMS:
        n=len(d.inventory[a]['reasonable'])
        full[a].update(reasonable=n,rate=n/1500,requests=1500)
    summary={}
    for k in request[0]:
        if k=='rep':continue
        q=stats([x[k] for x in request])
        diff=full['C2'][k]-full['C0'][k]
        q.update(point=diff,centered95=[q['low']+diff-q['mean'],q['high']+diff-q['mean']])
        summary[k]=q
    bsummary={}
    for b in (*BUDGETS,0):
        r=[x for x in budget if x['B']==b]
        bsummary[b]=dict(draws=len(r),stats={k:stats([x[k] for x in r]) for k in vals} if len(r)>=1000 else None)
    write('statistics/bootstrap_summary.json',dict(full=full,fixed_request=summary,fixed_valid=bsummary,
          common_capacity=stats([x['common'] for x in cov])))
    print('P72 paired bootstrap complete',flush=True)

def main():
    cpu()
    t=time.monotonic()
    d=Data()
    # Dry size contract before aggregate output.
    rr=rng_for('fixture')
    a=rr.choice(d.inventory['C0']['unique'],100,replace=False)
    assert d.metrics(a,False)['E3']==100 and len(d.unique(a))==100
    print('P72 finite-sample contract PASS',flush=True)
    fixed(d)
    bootstrap(d)
    print('P72 statistics seconds',round(time.monotonic()-t,1),flush=True)

if __name__=='__main__':main()
