"""Frozen response-level geometry and composition analysis for P30-A."""
from collections import defaultdict,Counter
from itertools import combinations
import math
import warnings
import numpy as np
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
from pymatgen.core import Structure
from p70 import *
from ingest70 import guarded,geometry_match
from graph65 import Graph,equivalent
from geometry38 import metric

ARMS=('C0','C2')
TH=.20
NEAR=.05
CURVE=(25,50,75,100,150,200)


def summarize_counts(a):
    v=np.array(sorted(Counter(a).values()),dtype=float)
    if len(v)==0:return dict(n=0,types=0)
    p=v/v.sum()
    e=float(-np.log(p)@p)
    g=float(2*(np.arange(1,1+len(v))@v)/(len(v)*v.sum())-(len(v)+1)/len(v))
    return dict(n=int(v.sum()),types=len(v),entropy=e,effective=math.exp(e),top10=float(p[-10:].sum()),
                top20=float(p[-20:].sum()),gini=g,hhi=float(p@p),largest=float(p[-1]),
                singleton_share=float((v==1).mean()),repeat_fraction=float(1-len(v)/v.sum()),
                occupancy=sorted(map(int,v),reverse=True))


def ps(x):
    data=np.array(x,dtype=float)
    data=data[np.isfinite(data)]
    return {'p025':float(np.quantile(data,.025)),'median':float(np.median(data)),
            'p975':float(np.quantile(data,.975)),'mean':float(data.mean()),'n':len(data)} if len(data) else None


def structure_key(q):
    return q['task'],q['train_seed'],q['slot'],q['sample_id']


class Archive:
    def __init__(self,records):
        self.r=sorted([q for q in records if 'geometry' in q],key=structure_key)
        self.n=len(self.r)
        self.f=np.asarray([p['formula'] for p in self.r])
        self.n_atoms=np.asarray([p['n_atoms'] for p in self.r])
        self.ids_by={a:np.array([i for i,q in enumerate(self.r) if q['arm']==a],dtype=int) for a in ARMS}
        self.d,self.angle=metric([q['geometry'] for q in self.r])
        self.d=(self.d+self.d.T)*.5
        np.fill_diagonal(self.d,0.)
        f,c,v=map(np.asarray,zip(*(q['geometry'][:3] for q in self.r),strict=True))
        l=np.log(v)
        self.parts=np.stack([1-np.clip(f@f.T,0,1),1-np.clip(c@c.T,0,1),1-np.exp(-abs(l[:,None]-l[None,:]))])
        self.ang_hash=[tuple(np.round(q['geometry'][3],8)) if np.linalg.norm(q['geometry'][3])>0 else None for q in self.r]
        self.G=np.full(self.n,-1,dtype=int)
        self.A=np.zeros((self.n,self.n),bool)  # frozen symmetric two-way E3 verdict
        self.unknown=np.zeros_like(self.A)
        self.coarse_e2=np.zeros((self.n,self.n),dtype=np.int8)
        self.coarse_e2.fill(-1)

    def comparisons(self):
        st=[Structure.from_dict(read(q['structure_json']['path'])) for q in self.r]
        g=[Graph(tuple(r['voltage']['symbols']),tuple((i,j,tuple(t)) for i,j,t in r['voltage']['normalized_edges']))
           if r.get('voltage') else None for r in self.r]
        self.coarse_e2.fill(0)
        gg=defaultdict(list)
        ff=defaultdict(list)
        for k,(gr,f) in enumerate(zip(g,self.f,strict=True)):
            ff[f].append(k)
            if gr is None:self.coarse_e2[k,:]=-1;self.coarse_e2[:,k]=-1
            else:gg[gr.bucket].append(k)
        results=[]
        frozen=[]
        for _,sel in ff.items():
            for a,b in combinations(sel,2):
                v,e=guarded(geometry_match,st[a],st[b])
                if e:self.unknown[a,b]=self.unknown[b,a]=True
                else:self.A[a,b]=self.A[b,a]=v[0]
                frozen.append(dict(a=a,b=b,id_a=self.r[a]['sample_id'],id_b=self.r[b]['sample_id'],
                                   result='UNKNOWN' if e else 'EQUAL' if v[0] else 'DIFFERENT',
                                   one_way=v[1] if v else None,error=e))
        for _,sel in gg.items():
            for a,b in combinations(sel,2):
                v,e=guarded(equivalent,g[a],g[b])
                x=-1 if e or v.verdict=='UNKNOWN' else 1 if v.verdict=='EQUAL' else 0
                self.coarse_e2[a,b]=self.coarse_e2[b,a]=x
                results.append(dict(a=a,b=b,id_a=self.r[a]['sample_id'],id_b=self.r[b]['sample_id'],
                         verdict='UNKNOWN' if e else v.verdict,witness=None if e else vars(v),
                         mapping_policy='first exact witness or capped UNKNOWN',error=e))
        # Union only exact positive edges. Unadjudicated candidate group memberships
        # stay unassigned if no exact positive resolves the ambiguity.
        root=list(range(self.n))
        def find(x):
            while root[x]!=x:
                root[x]=root[root[x]]
                x=root[x]
            return x
        for i,j in zip(*np.where(np.triu(self.coarse_e2==1,1)),strict=True):
            a,b=sorted((find(i),find(j)))
            root[b]=a
        for i,x in enumerate(g):
            if x is not None:
                ambiguous=any(self.coarse_e2[i,j]<0 and find(i)!=find(j) for j in gg[x.bucket] if i!=j)
                if not ambiguous:self.G[i]=find(i)
        table('structures/structure_matcher.csv',frozen)
        write('periodic_graph/equivalence_pairs.json',results)
        for i,r in enumerate(self.r):
            r['catalogue_position']=i
            r['graph_family']=int(self.G[i]) if self.G[i]>=0 else None
            r['e3_unresolved']=int(self.unknown[i].sum())
        write('geometry/catalogue_index.json',self.r)
        np.savez_compressed(H/'geometry/frozen_distances.npz',distance=self.d,angle=self.angle,components=self.parts,
                            E3=self.A,E3_unknown=self.unknown,E2=self.coarse_e2,E2_family=self.G)
        return self

    def unique(self,idx):
        # Physical duplicates share an archive index and never increase unique counts.
        seen=[]
        for i in sorted(set(idx)):
            if not (self.unknown[i,seen].any() or self.A[i,seen].any()):seen.append(i)
        return np.asarray(seen,dtype=int)

    def scope(self,rr):
        rr=np.asarray(rr,dtype=int)
        d=self.d[np.ix_(rr,rr)]
        upper=np.triu_indices(len(rr),1)
        dist=d[upper]
        n0=d.copy()
        np.fill_diagonal(n0,np.inf)
        near=n0.min(1) if len(rr)>1 else np.array([])
        i,j=rr[upper[0]],rr[upper[1]]
        angles=self.angle[i,j]; aa=np.isfinite(angles)
        resolved=self.G[rr][self.G[rr]>=0]
        reps=[self.r[i] for i in rr]
        ref_unknown=sum(bool(x['reference_unresolved']['e3']) for x in reps)
        uniq=sum(x['matches']['supervised'] is None and not x['reference_unresolved']['e3'] for x in reps)
        ext=sum(not any(x['matches'].values()) and not x['reference_unresolved']['e3'] for x in reps)
        near_vals=[float(x) for x in np.quantile(near,[.1,.5,.9])] if len(near) else [None]*3
        values=[float(x) for x in np.quantile(dist,[.1,.5,.9])] if len(dist) else [None]*3
        v=dict(n=len(rr),pair=float(dist.mean()) if len(dist) else None,p10=values[0],median=values[1],p90=values[2],
               nearest=float(near.mean()) if len(near) else None,nn_p10=near_vals[0],nn_median=near_vals[1],nn_p90=near_vals[2],
               near_fraction=float((near<=NEAR).mean()) if len(near) else None,
               angle=float(angles[aa].mean()) if aa.any() else None,
               angle_patterns=len({self.ang_hash[x] for x in rr if self.ang_hash[x] is not None}),
               angle_nonzero=sum(self.ang_hash[x] is not None for x in rr),
               graph_known=len(resolved),graph_classes=len(set(resolved)),strict=uniq,expanded=ext,reference_unresolved=ref_unknown)
        return v

    def strata(self,ix,sized=True):
        groups=defaultdict(list)
        for i in ix:
            r=self.r[i]
            key=(r['task'],r['condition'],r['system'],r['formula'])
            if sized:key+=(r['n_atoms'],)
            groups[key].append(i)
        return groups

    def composition_match(self,a,b,sized=True,detail=True):
        x,y=self.strata(a,sized),self.strata(b,sized)
        shared=sorted(x.keys()&y.keys())
        s=[]
        for key in shared:
            i,j=x[key],y[key]
            ids_a,ids_b=np.array(i),np.array(j)
            c1,d1=len(i),len(j)
            v=dict(key=key,n_C0=c1,n_C2=d1,n_each=min(c1,d1))
            if c1>=2 and d1>=2:
                ids=(ids_a,ids_b)
                t=[]
                for ix in ids:
                    a0,b0=np.triu_indices(len(ix),1)
                    d=self.d[ix[a0],ix[b0]]
                    z=[float(np.quantile(d,f)) for f in (.1,.5,.9)]
                    t.append((float(d.mean()),z))
                v.update(C0=t[0][0],C2=t[1][0],delta=t[1][0]-t[0][0],q_C0=t[0][1],q_C2=t[1][1])
            if detail:
                for ax,ix in zip(ARMS,(ids_a,ids_b),strict=True):
                    s3=[self.r[k] for k in ix]
                    v[f'{ax}_graph_classes']=len(set(self.G[ix][self.G[ix]>=0]))
                    v[f'{ax}_out_of_train']=sum(not j['matches']['supervised'] and not j['reference_unresolved']['e3'] for j in s3)
            s.append(v)
        usable=[r for r in s if 'delta' in r]
        q=[r['delta'] for r in usable]
        w=[r['n_each'] for r in usable]
        return dict(shared=len(s),both_ge2=len(usable),n_each=sum(w),
                    source_structs_C0=sum(len(x[u]) for u in shared),source_structs_C2=sum(len(y[u]) for u in shared),
                    delta_equal=float(np.mean(q)) if q else None,delta_weighted=float(np.average(q,weights=w)) if q else None,
                    strata=s if detail else [])

    def clusters(self,a,b,cut=TH,detail=False):
        ids=np.concatenate((a,b))
        n=len(ids)
        if not n:return {},None
        mat=self.d[np.ix_(ids,ids)]
        labels=np.zeros(n,dtype=int) if n<2 else fcluster(linkage(squareform(mat,checks=False),
                      method='complete'),t=cut,criterion='distance')
        tota=Counter(labels)
        rs={}
        c,d=labels[:len(a)],labels[len(a):]
        u,v=set(c),set(d)
        rs.update(shared=len(u&v),C0_only=len(u-v),C2_only=len(v-u),pool_families=len(tota))
        for ar,cs,ix in zip(ARMS,(c,d),(a,b),strict=True):
            data=summarize_counts(cs)
            dis=self.d[np.ix_(ix,ix)].copy()
            np.fill_diagonal(dis,np.inf)
            dis[np.equal.outer(cs,cs)]=np.inf
            dmin=dis.min(1) if len(ix)>1 else []
            finite=[x for x in dmin if math.isfinite(x)]
            data.update(rare_clusters=len(set(cs)&{k for k,m in tota.items() if m<=2}),
                        nearest_other_cluster=float(np.mean(finite)) if finite else None)
            rs[ar]=data
        return rs,dict(ids=ids.tolist(),clusters=labels.tolist()) if detail else None

    def decompose(self,ix,detail=True):
        a,b=np.triu_indices(len(ix),1)
        i,j=ix[a],ix[b]
        eq=self.f[i]==self.f[j]
        dist=self.d[i,j]
        e2=self.coarse_e2[i,j].copy()
        e2[i==j]=1
        categories={'same_formula':eq,'different_formula':~eq,
                    'same_formula_same_graph':eq&(e2==1),
                    'same_formula_different_graph':eq&(e2==0),
                    'same_formula_unknown_graph':eq&(e2<0)}
        o={}
        for k,kk in categories.items():
            count=int(kk.sum())
            out=dict(pair_count=count,occupancy=count/len(eq) if len(eq) else None,
                     mean=float(dist[kk].mean()) if count else None,
                     graph_distance=float((e2[kk&(e2>=0)]==0).mean()) if (kk&(e2>=0)).any() else None)
            if detail:
                pairs_i,pairs_j=i[kk],j[kk]
                out['n_structures']=len(set(pairs_i)|set(pairs_j))
                ids=np.unique(np.r_[pairs_i,pairs_j])
                out['matched_training']=sum(bool(self.r[t]['matches']['supervised']) for t in ids)
                out['quartiles']=np.quantile(dist[kk],[.1,.5,.9]).tolist() if count else None
            o[k]=out
        if detail:
            flag=eq&(e2==1)&~self.A[i,j]&~self.unknown[i,j]&(i!=j)
            o['same_graph_different_E3']=dict(pair_count=int(flag.sum()),
              mean=float(dist[flag].mean()) if flag.any() else None,
              witnesses=[dict(i=int(A),j=int(B),a=self.r[A]['sample_id'],b=self.r[B]['sample_id'],
                   d=float(self.d[A,B])) for A,B in zip(i[flag],j[flag],strict=True)])
        return o


def by(items,fn):
    d=defaultdict(list)
    for i in items:d[fn(i)].append(i)
    return d


def balanced(r,aa,bb,rng,fn=None):
    groups=lambda u:by(u,lambda i:fn(r[i]) if fn else 0)
    a,b=groups(aa),groups(bb)
    l=[];w=[]
    for k in sorted(a.keys()&b.keys()):
        x,y=a[k],b[k]
        n=min(len(x),len(y))
        if n:
            l.extend(rng.choice(x,n,replace=False));w.extend(rng.choice(y,n,replace=False))
    return np.asarray(l,dtype=int),np.asarray(w,dtype=int)


def table_curve(obj,a,b,rng):
    result=[]
    available=min(len(a),len(b))
    for n in tuple(sorted(set(CURVE+(available,)))):
        if n<2 or n>available:continue
        for j in range(B):
            l=rng.choice(a,n,replace=False);q=rng.choice(b,n,replace=False)
            a0,a1=obj.scope(l),obj.scope(q)
            result.append(dict(draw=j,n=n,**{f'{ax}_{k}':z[k] for ax,z in zip(ARMS,(a0,a1),strict=True)
                for k in ('pair','nearest','median','p10','p90','angle_patterns','graph_classes','strict')}))
    table('statistics/sample_size_sensitivity.csv',result)
    return [
        dict(n=n,**{k:ps([r[k] for r in result if r['n']==n and r[k] is not None])
               for k in ('C0_pair','C2_pair','C0_nearest','C2_nearest')})
        for n in sorted(set(r['n'] for r in result))]


def paired_bootstrap(obj,inputs,point,rng,paired):
    strata=defaultdict(set)
    for q in inputs:
        strata[q['task'],q['train_seed']].add(q['group'])
    grouper={k:sorted(v) for k,v in strata.items()}
    it={a:by(obj.ids_by[a],lambda i:obj.r[i]['group']) for a in ARMS}
    rows_=[]
    block_receipts=[]
    for j in range(B):
        def resample_groups():
            return [str(v) for _,g in sorted(grouper.items()) for v in rng.choice(g,len(g),replace=True)]
        bs=resample_groups()
        other=bs if paired else resample_groups()
        block_receipts.append(dict(draw=j,blocks_C0=bs,blocks_C2=other))
        l,q=[obj.unique([x for m in groups for x in it[arm].get(m,())]) for arm,groups in zip(ARMS,(bs,other),strict=True)]
        u,v=balanced(obj.r,l,q,rng,lambda z:(z['task'],z['train_seed']))
        cl,_=obj.clusters(u,v)
        d1,d2=obj.scope(u),obj.scope(v)
        vals={}
        for ar,rs,vec in zip(ARMS,(d1,d2),(u,v),strict=True):
            dip=obj.decompose(vec,False)
            comps=summarize_counts(obj.f[vec])
            vals.update({f'{ar}_{k}':t for k,t in rs.items()},
                        **{f'{ar}_cluster_{k}':t for k,t in cl[ar].items() if k!='occupancy'},
                        **{f'{ar}_{k}_pair_distance':z['mean'] for k,z in dip.items()},
                        **{f'{ar}_composition_{k}':v for k,v in comps.items() if k!='occupancy'})
        cm=obj.composition_match(l,q,detail=False)
        rows_.append(dict(draw=j,n_each=len(u),unique_C0=len(l),unique_C2=len(q),**vals,
                        exact_layers=cm['both_ge2'],exact_n=cm['n_each'],exact_delta=cm['delta_equal'],
                        coverage_ok=cm['both_ge2']>=5 and cm['n_each']>=20,
                        shared_clusters=cl['shared'],only_C0_clusters=cl['C0_only'],only_C2_clusters=cl['C2_only']))
    write('statistics/bootstrap_blocks.json',block_receipts)
    table('statistics/paired_bootstrap.csv',rows_)
    u,v=point
    before=dict(C0=obj.scope(u)|{'cluster_effective':obj.clusters(u,v)[0]['C0']['effective']},
                C2=obj.scope(v)|{'cluster_effective':obj.clusters(u,v)[0]['C2']['effective']})
    v={}
    for k in ('pair','nearest','angle','angle_patterns','graph_classes','strict','cluster_effective','near_fraction'):
        raw=[t['C2_'+k]-t['C0_'+k] for t in rows_ if t['C2_'+k] is not None and t['C0_'+k] is not None]
        p=before['C2'][k]-before['C0'][k]
        v[k]=dict(bootstrap=ps(raw),centered=ps(np.asarray(raw)-np.mean(raw)+p),point_delta=p)
    elig=[r for r in rows_ if r['coverage_ok'] and r['exact_delta'] is not None]
    v['composition_match_coverage']=dict(draws_with_any=sum(t['exact_layers']>0 for t in rows_),
        eligible=len(elig),ci95=ps([r['exact_delta'] for r in elig]))
    return v,ps([r['n_each'] for r in rows_])


def main():
    cpu(); warnings.filterwarnings('ignore')
    raw=read('structures/P30_response_records.json')
    o=Archive(raw).comparisons()
    r=np.random.default_rng(sid('P30-population-settings'))
    rr={a:o.unique(o.ids_by[a]) for a in ARMS}
    aa,bb=[rr[a] for a in ARMS]
    n=min(len(aa),len(bb))
    n3=read(P30/'data/A_statistics.json')['metrics']
    n1={a:o.scope(rr[a]) for a in ARMS}
    equal_rec=[]
    pair_first=balanced(o.r,aa,bb,r,lambda z:(z['task'],z['train_seed']))
    for j in range(B):
        l,v=balanced(o.r,aa,bb,r,lambda z:(z['task'],z['train_seed']))
        c,_=o.clusters(l,v)
        q={ar:o.scope(ix)|dict(cluster_effective=c[ar]['effective']) for ar,ix in zip(ARMS,(l,v),strict=True)}
        equal_rec.append(dict(draw=j,n_each=len(l),**{ax+'_'+k:val for ax,vals in q.items() for k,val in vals.items()}))
    table('statistics/size_matched_point_draws.csv',equal_rec)
    point={ax:{k:float(np.mean([row[f'{ax}_{k}'] for row in equal_rec])) for k in
                ('pair','nearest','angle','angle_patterns','graph_classes','strict','cluster_effective','near_fraction')}
          for ax in ARMS}
    # Use mean conditional-on-catalogue downsampling for centering.
    boot,boot_n=paired_bootstrap(o,raw,pair_first,np.random.default_rng(sid('paired-request')),
                                paired=read('source_audit/protocol_identity.json')['paired'])
    for k in ('pair','nearest','angle','angle_patterns','graph_classes','strict','cluster_effective','near_fraction'):
        shift=(point['C2'][k]-point['C0'][k])-boot[k]['point_delta']
        boot[k]['point_delta']+=shift
        for x in ('p025','median','p975','mean'):boot[k]['centered'][x]+=shift
    t,labels=o.clusters(aa,bb,detail=True)
    ce,le=o.clusters(*pair_first,detail=True)
    curves=table_curve(o,aa,bb,np.random.default_rng(sid('curves')))
    ref_comp=Counter(q['formula'] for q in rows('manifests/reference_library.csv') if q['collection']=='supervised')
    diag={}
    for arm in ARMS:
        ix=rr[arm]
        t0=n1[arm]
        loose=o.ids_by[arm]
        ifn=read(P30/'data/A_statistics.json')['metrics'][arm]
        same_old=set(ifn['unique_ids'])=={o.r[j]['sample_id'] for j in ix}
        comp=summarize_counts(o.f[ix])
        comp.update(rare_coverage=len({o.f[i] for i in ix if ref_comp[o.f[i]]==1}),
                    unknown_formula=len({o.f[i] for i in ix if ref_comp[o.f[i]]==0}),
                    n_atoms_median=float(np.median(o.n_atoms[ix])),
                    same_size_distribution=dict(Counter(map(int,o.n_atoms[ix]))))
        jud=o.G[ix]
        geo=[float(x[o1,o2].mean()) for x in o.parts for o1,o2 in
             [tuple(ix[j] for j in np.triu_indices(len(ix),1))]]
        supported=[q for q in raw if q['arm']==arm]
        cflag={k:sum(row['flags'][k] for row in supported) for k in PHYS}
        cflag['c2_replay']=sum(q['c2_replay'] for q in supported)
        diag[arm]=dict(**t0,counts=cflag,requests=len(supported),all_reasonable=o.scope(loose),
                       archived_unique_match=same_old,original_unique=ifn['unique'],original_dist=ifn['structural_distance'],
                       duplicate_rate=1-len(ix)/len(loose),composition=comp,graph=summarize_counts(jud[jud>=0]),
                       graph_ref_matches=dict(Counter(k for j in ix for k,v in o.r[j]['graph_matches'].items() if v)),
                       normalized_repeat_records=sum(q.get('voltage',{}).get('normalized_duplicates',0)>0 for q in o.r if q['arm']==arm),
                       components=geo,d_geometry=o.decompose(ix),all_decomposition=o.decompose(loose),
                       missing=dict(Counter(q['status'] for q in supported if 'geometry' not in q)))
    # Balance target context and raw endpoint atom count on a common discrete support.
    sized=[]
    for j in range(B):
        u,v=balanced(o.r,aa,bb,r,lambda z:(z['task'],z['condition'],z['system'],z['n_atoms']))
        ss=[o.scope(x)['pair'] for x in (u,v)]
        sized.append(dict(n=len(u),C0=ss[0],C2=ss[1],delta=ss[1]-ss[0] if None not in ss else None))
    table('statistics/size_condition_standardization.csv',sized)
    exact=o.composition_match(aa,bb);loose=o.composition_match(aa,bb,sized=False)
    el=sorted({(q['group'],q['slot']) for q in o.r if q['arm']=='C0'}&{(q['group'],q['slot']) for q in o.r if q['arm']=='C2'})
    matched_c={a:o.unique([x for x in o.ids_by[a] if (o.r[x]['group'],o.r[x]['slot']) in el]) for a in ARMS}
    result=dict(arms=diag,point=point,boot=boot,bootstrap_n=boot_n,matched_n=len(pair_first[0]),unrestricted_n=n,
              curves=curves,clusters=t,clusters_equal=ce,sensitivity={str(t):o.clusters(*pair_first,cut=t)[0] for t in (.15,.2,.25)},
              exact=exact,formula_only=loose,
              same_success={a:o.scope(v) for a,v in matched_c.items()},
              standardized_cell_size={k:ps([x[k] for x in sized if x[k] is not None]) for k in ('n','C0','C2','delta')})
    write('composition/strict_strata.json',exact)
    write('composition/formula_only_strata.json',loose)
    write('clustering/partitions.json',dict(pooled=labels,equal=le))
    write('statistics/P30_analysis.json',result)
    print('P70 main stats', {k:(v['n'],v['pair']) for k,v in diag.items()},boot['pair'],flush=True)

if __name__=='__main__':main()
