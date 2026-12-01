"""P71 request-group, composition-group and graph-group diversity estimates."""
from collections import Counter,defaultdict
from itertools import combinations
import math
import time

import numpy as np
from scipy.cluster.hierarchy import fcluster,linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from common71 import *

N_BOOT=2000
RNG=71710001
VOL_BOUNDS=np.array([2,10,20,40,80,150])
SRC=H/'reconstruction/results'


def avg(z):
    return float(np.mean(z)) if len(z) else None

def q(x,p):
    return np.quantile(np.asarray(x,dtype=float),p).tolist() if len(x) else None

def counts(labels):
    c=Counter(labels)
    if not c:return dict(n=0,types=0,entropy=None,effective=None,hhi=None,top10=None,
                         largest=None,singleton=None,repeat=None)
    v=np.sort(np.fromiter(c.values(),dtype=float))
    p=v/v.sum()
    ent=float(EMAIL_REDACTED(p))
    return dict(n=int(v.sum()),types=len(v),entropy=ent,effective=math.exp(ent),hhi=float(p@p),
                top10=float(p[-10:].sum()),largest=float(p[-1]),singleton=float((v==1).mean()),
                repeat=float(1-len(v)/v.sum()))

def key_condition(r):
    return json.dumps(r['condition'],sort_keys=True,separators=(',',':'))

def groupkey(r,n=0):
    out=(r['task'],key_condition(r),r['system'],r['formula'])
    if n>=1:out+=(r['n_nodes'],r['primitive_sites'])
    if n==2:out+=(int(np.searchsorted(VOL_BOUNDS,r['volume_atom'],side='right')-1),)
    if n>=3:out+=(r['E2_group'],)
    return out

def ci(vals,point=None):
    clean=[float(x) for x in vals if x is not None and np.isfinite(x)]
    return dict(n=len(clean),raw95=q(clean,[.025,.975]),
                centered95=q(np.asarray(clean)+point-np.mean(clean),[.025,.975]) if clean and point is not None else None)

class Audit:
    def __init__(self):
        self.z=read('geometry/catalogue.json')
        self.r=[read(f) for f in sorted(SRC.glob('*/*/*/*.json'))]
        ii={x['sample_id']:i for i,x in enumerate(self.z)}
        self.ids=defaultdict(list)
        self.track=defaultdict(list)
        for r in self.r:
            self.track[r['track'],r['arm']].append(r)
            if r['sample_id'] in ii:self.ids[r['track'],r['arm']].append(ii[r['sample_id']])
        with np.load(H/'geometry/P71_distances.npz',allow_pickle=False) as z:
            self.d=z['distance'];self.angle=z['angle'];self.e3=z['E3'];self.one_way=z['E3_one_way']
        self.bad=[set(np.flatnonzero(x!=0)) for x in self.e3]
        supervision=Counter(x['formula'] for x in rows(P70/'manifests/reference_library.csv') if x['collection']=='supervised')
        self.formula=[r['formula'] for r in self.z]
        self.rare=np.array([supervision[a]==1 for a in self.formula])
        def outside(x,keys):
            return all(not x['matches'][k] and not x['ref_unknown'][k] for k in keys)
        self.strict=np.array([outside(x,['supervised']) for x in self.z])
        self.expanded=np.array([outside(x,['supervised','external']) for x in self.z])
        self.graph=[x['E2_group'] for x in self.z]
        self.normalized_graph=[x['E2_normalized_group'] for x in self.z]
        self.n_atoms=np.array([x['n_nodes'] if x['n_nodes'] is not None else np.nan for x in self.z])
        self.v=np.array([x['volume_atom'] for x in self.z])
        self.raw_by_group=defaultdict(list)
        self.geom_by_group=defaultdict(list)
        for r in self.r:
            self.raw_by_group[r['arm'],r['request_group']].append(r)
        for i,r in enumerate(self.z):
            self.geom_by_group[r['arm'],r['group']].append(i)

    def unique(self,ids):
        seen=set()
        for x in sorted(set(ids)):
            if not self.bad[x]&seen:seen.add(x)
        return np.fromiter(sorted(seen),dtype=int)

    def geometry(self,ix,detail=False):
        if len(ix)<2:return dict(pair=None,nearest=None)
        d=self.d[np.ix_(ix,ix)]
        n=len(ix)
        res=dict(pair=float(d.sum(dtype=np.float64)/(n*(n-1))))
        np.fill_diagonal(d,np.inf)
        res['nearest']=float(d.min(1).mean())
        if detail:
            u,v=np.triu_indices(n,1)
            a=self.angle[np.asarray(ix)[u],np.asarray(ix)[v]]
            res.update(quantiles=q(d[u,v],[.1,.5,.9,.95]),angle_pair=avg(a[np.isfinite(a)]),
                       nearest_quantiles=q(d.min(1),[.1,.5,.9,.95]),
                       near_fraction=float((d.min(1)<=.05).mean()))
        return res

    def scope(self,ids,detail=False):
        candidates=self.unique(ids)
        z=[self.z[i] for i in candidates]
        graph_all=counts(self.graph[i] for i in set(ids) if self.graph[i] is not None)
        graph_unique=counts(self.graph[i] for i in candidates if self.graph[i] is not None)
        comp=counts(x['formula'] for x in z)
        return dict(unique=len(candidates),geometry_n=len(set(ids)),strict=int(self.strict[candidates].sum()),
            expanded=int(self.expanded[candidates].sum()),formulas=comp['types'],composition=comp,
            rare=len(set(self.formula[i] for i in candidates if self.rare[i])),
            E2=graph_unique['types'],E2_normalized=len(set(self.normalized_graph[i] for i in candidates
                    if self.normalized_graph[i] is not None)),graph_any=graph_all,graph=graph_unique,
            composition_raw=counts(self.formula[i] for i in set(ids)),
            **self.geometry(candidates,detail=detail))

    def catalogue(self,part,arm):
        return self.ids[part,arm]

    def output(self,part,arm,detail=True):
        all_=self.track[part,arm]
        r=self.scope(self.catalogue(part,arm),detail=detail)
        n=len(all_)
        c=Counter(x['status'] for x in all_)
        eligible=[x for x in all_ if 'formation_energy_per_atom' in x['condition']]
        good=[x for x in eligible if x.get('eform_proxy') is not None and x['reasonable']]
        errors=[abs(z['eform_proxy']-z['condition']['formation_energy_per_atom']) for z in good]
        by_formula=defaultdict(list)
        for x,e in zip(good,errors,strict=True):by_formula[x['composition']].append(e)
        by_formula={k:dict(n=len(vals),MAE=avg(vals),hit35=sum(v<=.35 for v in vals)) for k,vals in by_formula.items()}
        r.update(requests=n,reasonable=sum(x['reasonable'] for x in all_),
            full=sum(x['full_reconstruction'] for x in all_),parsed=sum(x['parse_ok'] for x in all_),
            convergence_false=sum(x.get('relax_converged') is False for x in all_),statuses=dict(c),
            proxy=dict(n=len(good),eligible=len(eligible),MAE=avg(errors),hit35=sum(v<=.35 for v in errors),
                       by_formula=by_formula),timestamp=time.time())
        return r

    def matched_keys(self,a,b,k):
        out=[]
        groups=[]
        for ids in (a,b):
            d=defaultdict(list)
            for i in self.unique(ids):d[groupkey(self.z[i],k)].append(i)
            groups.append(d)
        t,u=groups
        for key in sorted(t.keys()&u.keys(),key=str):
            out.append(dict(key=key,ids_C0=list(map(int,t[key])),ids_C2=list(map(int,u[key])),C0=len(t[key]),C2=len(u[key]),
                    C0_graph=counts(self.graph[i] for i in t[key] if self.graph[i] is not None),
                    C2_graph=counts(self.graph[i] for i in u[key] if self.graph[i] is not None),
                    C0_dist=self.geometry(t[key],detail=True),C2_dist=self.geometry(u[key],detail=True)))
        return out

    def balanced_geometry(self,c0,c2,n_boot=2000):
        if not c0 or not c2:return {}
        rng=np.random.default_rng(RNG+31)
        a=self.unique(c0)
        b=self.unique(c2)
        groups=[]
        for ix in (a,b):
            d=defaultdict(list)
            for i in ix:
                r=self.z[i]
                d[r['task'],r['seed'],key_condition(r),r['system']].append(i)
            groups.append(d)
        t,u=groups
        pairs=[(t[k],u[k],min(len(t[k]),len(u[k]))) for k in sorted(t.keys()&u.keys())]
        output=[]
        for _ in range(n_boot):
            left,right=[np.concatenate([rng.choice(x[i],x[2],replace=False) for x in pairs]).astype(int) for i in (0,1)]
            l,r=self.geometry(left),self.geometry(right)
            output.append(dict(n=len(left),C0=l['pair'],C2=r['pair'],delta=r['pair']-l['pair'],
                               nearest_delta=r['nearest']-l['nearest']))
        table('statistics/natural_equal_size.csv',output)
        return {k:dict(mean=avg([x[k] for x in output]),interval95=q([x[k] for x in output],[.025,.975]))
                for k in output[0]}

    def cluster(self,part):
        left,right=[self.unique(self.ids[part,a]) for a in ARMS]
        all_=np.concatenate([left,right])
        if len(all_)<2:return {}
        mat=self.d[np.ix_(all_,all_)]
        cluster=fcluster(linkage(squareform(mat,checks=False),method='complete'),t=.2,criterion='distance')
        x=cluster[:len(left)];y=cluster[len(left):]
        table(f'geometry/{part}_cluster_assignment.csv',[dict(sample_id=self.z[i]['sample_id'],cluster=int(j))
                                                for i,j in zip(all_,cluster,strict=True)])
        return dict(C0=counts(map(int,x)),C2=counts(map(int,y)),shared=len(set(x)&set(y)),
                    C0_only=len(set(x)-set(y)),C2_only=len(set(y)-set(x)))

    def association(self,part,arm):
        ids=self.ids[part,arm]
        if len(ids)<3:return {}
        d=self.d[np.ix_(ids,ids)].sum(1)/(len(ids)-1)
        cols={'nodes':self.n_atoms[ids],'volume_per_atom':self.v[ids]}
        z={}
        for k,x in cols.items():
            valid=np.isfinite(x)
            if valid.sum()>=3 and len(set(x[valid]))>1:
                z[k]=dict(n=int(valid.sum()),rho=float(spearmanr(x[valid],d[valid]).statistic))
        return z

    def natural_bootstrap(self,part):
        group=defaultdict(set)
        for r in self.track[part,'C0']:
            group[r['task'],r['train_seed']].add(r['request_group'])
        batches=[sorted(q) for _,q in sorted(group.items())]
        if not batches:return {}
        rng=np.random.default_rng(RNG)
        metrics=['reasonable_rate','unique','strict','expanded','formulas','E2','pair','nearest']
        orig={a:self.output(part,a,detail=False) for a in ARMS}
        block_orig={key:(len(vals),sum(t['reasonable'] for t in vals)) for key,vals in self.raw_by_group.items()}
        output=[]
        for _ in range(N_BOOT):
            drawn=[g for batch in batches for g in rng.choice(batch,len(batch),replace=True)]
            selected=set(drawn)
            scope={}
            for a in ARMS:
                ids=[i for g in selected for i in self.geom_by_group[a,g]]
                f=self.scope(ids)
                n=sum(block_orig[a,g][0] for g in drawn)
                r=sum(block_orig[a,g][1] for g in drawn)
                scope[a]=dict(f,reasonable_rate=r/n)
            output.append({k:scope['C2'][k]-scope['C0'][k] if scope['C2'][k] is not None and scope['C0'][k] is not None
                           else None for k in metrics})
        table(f'statistics/{part}_group_bootstrap.csv',output)
        orig['C0']['reasonable_rate']=orig['C0']['reasonable']/orig['C0']['requests']
        orig['C2']['reasonable_rate']=orig['C2']['reasonable']/orig['C2']['requests']
        return {k:ci([t[k] for t in output],orig['C2'][k]-orig['C0'][k]
                     if orig['C2'][k] is not None and orig['C0'][k] is not None else None) for k in metrics}

    def anchor_groups(self):
        anchor=read('composition_prefix/anchors.json')
        unique_ids=defaultdict(list)
        for a in ARMS:
            for i in self.ids['anchored',a]:
                unique_ids[self.z[i]['anchor'],a].append(i)
        rows_=[]
        for q in anchor:
            k=q['anchor']
            rr={}
            for a in ARMS:
                ids=unique_ids[k,a]
                ach=[r for r in self.track['anchored',a] if r['anchor']==k]
                m=self.scope(ids,detail=True)
                m.update(requests=len(ach),reasonable=sum(r['reasonable'] for r in ach),
                    anchored_match=sum(r['prefix_status']=='FIXED_INPUT_MATCH' for r in ach),
                    prefix_status=Counter(r['prefix_status'] for r in ach))
                raw_uniq=self.unique(ids)
                distinct=len(set(self.graph[i] for i in ids if self.graph[i] is not None))
                # Rarefaction happens within the fixed anchor by independent valid request observations.
                m['distinct_raw_E2']=distinct
                rr[a]=m
            rows_.append(dict(anchor=k,formula=q['formula'],source_id=q['source_id'],n_nodes=q['n_nodes'],
                          target=q['condition'],system=q['target_system'],seen=q['train_formula_count'],**rr))
        return rows_

    def anchored_balance(self,rows_):
        """Equal counts of resolved reasonable endpoints within each fixed input."""
        by=defaultdict(list)
        for a in ARMS:
            for i in self.ids['anchored',a]:
                if self.graph[i] is not None:by[self.z[i]['anchor'],a].append(i)
        rng=np.random.default_rng(RNG+53)
        details=[]
        sims=defaultdict(list)
        for r in rows_:
            k=r['anchor']
            a,b=[by[k,z] for z in ARMS]
            n=min(len(a),len(b))
            if n<2:continue
            rr=[]
            for _ in range(500):
                x,y=[rng.choice(q,n,replace=False) for q in (a,b)]
                e0,e1=[counts(self.graph[i] for i in z) for z in (x,y)]
                rr.append([e1['types']-e0['types'],e1['effective']-e0['effective'],
                           self.geometry(y)['pair']-self.geometry(x)['pair']])
            z=np.mean(rr,axis=0)
            details.append(dict(anchor=k,n_each=n,difference_E2_count=float(z[0]),
                   difference_E2_effective=float(z[1]),difference_geometry=float(z[2])))
        keys=['difference_E2_count','difference_E2_effective','difference_geometry']
        for _ in range(N_BOOT):
            if details:
                v=rng.integers(len(details),size=len(details))
                for k in keys:sims[k].append(avg([details[i][k] for i in v]))
        table('statistics/anchored_equal_counts.csv',details)
        return dict(details=details,point={k:avg([r[k] for r in details]) for k in keys},
                    bootstrap={k:ci(sims[k]) for k in keys})

    def anchored_boot(self,anchors):
        rng=np.random.default_rng(RNG+1)
        normalized=('reasonable_rate','unique_rate','E2','graph_effective','pair','nearest')
        draw=[]
        actual=[]
        for g in anchors:
            row={}
            for a in ARMS:
                q=g[a]
                row[a]=dict(reasonable_rate=q['reasonable']/q['requests'] if q['requests'] else None,
                      unique_rate=q['unique']/q['requests'] if q['requests'] else None,E2=q['E2'],
                      graph_effective=q['graph_any']['effective'],pair=q['pair'],nearest=q['nearest'])
            actual.append({k:row['C2'][k]-row['C0'][k] if row['C2'][k] is not None and row['C0'][k] is not None else None
                           for k in normalized})
        for _ in range(N_BOOT):
            picked=rng.integers(len(actual),size=len(actual))
            draw.append({k:avg([actual[i][k] for i in picked if actual[i][k] is not None]) for k in normalized})
        table('statistics/anchor_group_bootstrap.csv',draw)
        return {k:dict(point=avg([t[k] for t in actual if t[k] is not None]),
                    actual_groups=sum(t[k] is not None for t in actual),**ci([z[k] for z in draw]))
                for k in normalized}

    def e2_summary(self,part):
        d=defaultdict(lambda:defaultdict(list))
        for a in ARMS:
            for i in self.ids[part,a]:
                r=self.z[i]
                if r['E2_group'] is not None:d[groupkey(r,3)][a].append(i)
        out=[]
        for k,sets in d.items():
            if max(map(len,sets.values()))<2 and len(sets)<2:continue
            obs={}
            for a in ARMS:
                ix=sets.get(a,[])
                ge=self.unique(ix)
                lattice=[]
                rdf_pair=[]
                same_tape=[];different_tape=[]
                for i,j in combinations(ix,2):
                    h,r=self.z[i],self.z[j]
                    s=np.log(np.array(h['lengths_A'])/np.array(r['lengths_A']))
                    v=(np.asarray(h['lattice_angles_deg'])-r['lattice_angles_deg'])/180
                    lattice.append(float(np.linalg.norm(np.r_[s,v])))
                    rdf_pair.append(float(1-np.clip(np.dot(h['geometry'][0],r['geometry'][0]),0,1)))
                    a0=same_tape if h['native_slices']==r['native_slices'] else different_tape
                    a0.append(float(self.d[i,j]))
                g=self.geometry(ge,detail=True)
                if len(ge)>=2:
                    z=self.d[np.ix_(ge,ge)]
                    g['clusters']=int(len(set(fcluster(linkage(squareform(z,checks=False),method='complete'),
                                       t=.2,criterion='distance'))))
                obs[a]=dict(ids=list(ix),samples=[self.z[i]['sample_id'] for i in ix],
                      n_requests=len(ix),groups=len({self.z[i]['group'] for i in ix}),
                      n_E3=len(ge),same_tape_mean=avg(same_tape),same_tape_pairs=len(same_tape),
                      different_tape_mean=avg(different_tape),different_tape_pairs=len(different_tape),
                      geometry=g,raw_geometry=self.geometry(ix,detail=True),adaptive_lattice_distance=avg(lattice),
                      PBC_radial_histogram_distance=avg(rdf_pair),
                      angle_patterns=len({tuple(np.round(self.z[i]['geometry'][3],8)) for i in ge
                                          if np.linalg.norm(self.z[i]['geometry'][3])>0}),
                      match_unknown=any(self.e3[i,j]<0 or self.one_way[i,j] for i,j in combinations(ix,2)))
            out.append(dict(key=k,**obs))
        good=[z for z in out if all(z[a]['n_requests']>=2 and not z[a]['match_unknown'] for a in ARMS)]
        values=[z['C2']['geometry']['pair']-z['C0']['geometry']['pair'] for z in good
                if z['C2']['geometry']['pair'] is not None and z['C0']['geometry']['pair'] is not None]
        rg=np.random.default_rng(RNG+2)
        bootstrap=rg.choice(values,size=(N_BOOT,len(values)),replace=True).mean(1).tolist() if values else []
        table(f'statistics/{part}_graph_group_bootstrap.csv',
            [dict(replicate=i,delta=v) for i,v in enumerate(bootstrap)] or [dict(status='NOT_ENOUGH_DISTINCT_GEOMETRIES')])
        return dict(groups=out,eligible=len(good),both_multigeometry=len(values),
                    within_geometry_difference=avg(values),interval=ci(bootstrap),
                    superset_repeated={a:sum(z[a]['n_requests']>=2 for z in out) for a in ARMS},
                    superset_multiE3={a:sum(z[a]['n_E3']>=2 for z in out) for a in ARMS})


def main():
    host()
    t=time.monotonic()
    a=Audit()
    details={}
    for part in ('development','natural','anchored'):
        arms=(*ARMS,'T108') if part=='development' else ARMS
        details[part]={q:a.output(part,q) for q in arms}
    print('Catalogues',[(k,{arm:x['unique'] for arm,x in v.items()}) for k,v in details.items()],flush=True)
    cover={}
    for track in ('development','natural','anchored'):
        a0,a2=[a.ids[track,q] for q in ARMS]
        cover[track]={str(j):a.matched_keys(a0,a2,j) for j in range(4)}
    write('composition/matching_strata.json',cover)
    seq=a.anchor_groups()
    write('composition/anchor_groups.json',seq)
    geo={p:a.e2_summary(p) for p in ('natural','anchored')}
    write('periodic_graph/same_E2_geometry.json',geo)
    graphs={p:{k:v for k,v in x.items() if k!='groups'} for p,x in geo.items()}
    cl={p:a.cluster(p) for p in ('natural','anchored','development')}
    assoc={p:{x:a.association(p,x) for x in ARMS} for p in ('natural','anchored')}
    boots={p:a.natural_bootstrap(p) for p in ('development','natural')}
    print('Natural bootstrap complete',time.monotonic()-t,flush=True)
    boots['anchored']=a.anchored_boot(seq)
    bal=a.anchored_balance(seq)
    eq=a.balanced_geometry(a.ids['natural','C0'],a.ids['natural','C2'])
    write('statistics/summary.json',dict(details=details,cover={p:{k:dict(shared=len(v),
       ge2=sum(min(r['C0'],r['C2'])>=2 for r in v),ge5=sum(min(r['C0'],r['C2'])>=5 for r in v),
       matched_slots=sum(min(r['C0'],r['C2']) for r in v),
       support_ge5=sum(min(r['C0'],r['C2']) for r in v if min(r['C0'],r['C2'])>=5))
       for k,v in z.items()} for p,z in cover.items()},graph_geometry=graphs,
       clustering=cl,correlations=assoc,bootstrap=boots,anchored_balanced=bal,natural_balanced=eq,
       elapsed_s=time.monotonic()-t,rng=RNG,repeats=N_BOOT))
    print('All summaries',round(time.monotonic()-t,1),flush=True)

if __name__=='__main__':main()
