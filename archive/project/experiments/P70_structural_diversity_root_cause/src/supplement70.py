"""Independent candidate-selection and serialization diagnostics on saved endpoints."""
from collections import defaultdict
from itertools import combinations
import gzip
import warnings
import numpy as np
from scipy.stats import pearsonr,spearmanr
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
from geometry38 import metric
from stats70 import summarize_counts,ps,TH
from p70 import *


def uniq(data,inds,order):
    adjacency=defaultdict(set)
    for i,r in enumerate(data):
        for j in r['assoc']:
            adjacency[i].add(j);adjacency[j].add(i)
    active=set()
    ix=[]
    for i in sorted(set(inds),key=order):
        z=data[i]
        if (z.get('geometry') and z.get('novel') and not adjacency[i]&active):
            ix.append(i);active.add(i)
    return ix


def ingredients(data):
    out=[]
    for i,p in enumerate(data):
        if p.get('geometry') is not None and p.get('novel'):
            out.append(i)
    dd,ang=metric([data[i]['geometry'] for i in out])
    dd=(dd+dd.T)*.5
    np.fill_diagonal(dd,0)
    return out,dd


def ordered_compositions(data,inds):
    c=defaultdict(list)
    for i in inds:
        r=data[i]
        mark=(r['target'],r['system'],tuple((el,v) for el,v in r['cell_contents']))
        c[mark].append(i)
    return c


def compare_selection(a,b,data,dm,ii,ka,kb):
    comps=['different_cif_set']
    ca,cb=ordered_compositions(data,a),ordered_compositions(data,b)
    obs=[]
    for key in sorted(ca.keys()&cb.keys()):
        x,y=ca[key],cb[key]
        same=sorted(set(x)&set(y))
        ss1=np.array([ii[z] for z in x]);ss2=np.array([ii[z] for z in y])
        pts=[]
        for s in (ss1,ss2):
            if len(s)>=2:
                l,r=np.triu_indices(len(s),1)
                pts.append(float(dm[s[l],s[r]].mean()))
            else:pts.append(None)
        obs.append(dict(a=ka,b=kb,key=key,n_a=len(x),n_b=len(y),n_overlap=len(same),
                        n_each=min(len(x),len(y)),D_a=pts[0],D_b=pts[1],
                        delta=pts[0]-pts[1] if None not in pts else None))
    valid=[o for o in obs if o['delta'] is not None]
    return dict(a=ka,b=kb,exact_shared=len(obs),eligible_strata=len(valid),
                n_each=sum(v['n_each'] for v in valid),overlap=len(set(a)&set(b)),
                shared_support_a=sum(len(ca[x]) for x in ca.keys()&cb.keys())/len(a) if a else None,
                shared_support_b=sum(len(cb[x]) for x in ca.keys()&cb.keys())/len(b) if b else None,
                delta=float(np.mean([v['delta'] for v in valid])) if valid else None),obs


def p69():
    path=P69/'metrics/cells/POOL_C2.json'
    dat=read(path)['rows']
    ids,d=ingredients(dat)
    ii={idx:i for i,idx in enumerate(ids)}
    order=lambda i:(dat[i]['slot'],dat[i]['draw'])
    catalog=uniq(dat,ids,lambda x:x)
    occ=[ii[i] for i in catalog]
    cl=fcluster(linkage(squareform(d[np.ix_(occ,occ)],checks=False),method='complete'),t=TH,criterion='distance')
    # Use E3 equivalence to map all usable candidates onto the pool catalogue.
    aliases={}
    active=set(catalog)
    for i in ids:
        if i in active:aliases[i]=i
        else:
            prior=[j for j in dat[i]['assoc'] if j in active]
            if prior:aliases[i]=min(prior)
    labels={k:int(v) for k,v in zip(catalog,cl,strict=True)}
    cost=read(P69/'metrics/statistics.json')
    summary={r['arm']:r for r in cost['summary'] if r['decoder']=='C2'}
    elected={r:read(P69/f'reranking/{r}.json')['selected'] for r in ('R0','R1','R2','R3','R4')}
    elected['A1']=[i for i in range(500) if dat[i].get('novel')]
    final={}
    by_arm={}
    full=[]
    cat_clusters=summarize_counts(cl)
    # A fixed pool reference maintains equal k and nearest-neighbor background across methods.
    distance=np.mean(d[:,occ],axis=1)
    cover={}
    for r,z in elected.items():
        raw=[i for i in z if i>=0]
        u=uniq(dat,raw,order if r!='A1' else lambda i:i)
        by_arm[r]=u
        assert len(u)==summary[r]['unique']
        excluded=set(ids)-set(raw)
        qs=[dat[i]['generated_log_probability'] for i in raw]
        cs=[dat[i]['formula'] for i in u]
        cx=[labels[aliases[i]] for i in u if i in aliases]
        no1=[i for i in u if dat[i].get('ref',{}).get('external')]
        no2=[i for i in u if dat[i].get('ref',{}).get('supervised')]
        adj_s=summarize_counts(cx)
        final[r]=dict(selected=len(raw),unique=len(u),excluded_eligible=len(excluded),comp=summarize_counts(cs),
                    likelihood=ps(qs),omitted_likelihood=ps([dat[i]['generated_log_probability'] for i in excluded]),
                    pool_distance=ps([distance[ii[i]] for i in u]),pool_clusters=adj_s,
                    excluded_pool_distance=ps([distance[ii[i]] for i in excluded]),
                    actual_lattice_sizes=ps([dat[i]['n_sites'] for i in u]),
                    external_matches=len(no1),supervised_matches=len(no2),union_matches=len(set(no1)|set(no2)),
                    cost=summary[r]['costs'],strict=summary[r]['strict'],expanded=summary[r]['expanded'],
                    unique_per_min=summary[r]['unique_per_min'],strict_per_min=summary[r]['strict_per_min'],
                    geometry=summary[r]['geometry'])
        cover[r]=set(aliases[i] for i in u if i in aliases)
        full.extend(dict(method=r,slot=dat[i]['slot'],candidate=i,id=dat[i]['id'],system=dat[i]['system'],
                         formula=dat[i]['formula'],n_atoms=dat[i]['n_sites'],logp=dat[i]['generated_log_probability'],
                         pool_k=labels.get(aliases.get(i)),distance_to_pool=float(distance[ii[i]]),
                         strict=dat[i]['novel']['strict'],expanded=dat[i]['novel']['expanded']) for i in u)
    joined=[]
    details=[]
    for a,b in combinations(elected,2):
        p,dt=compare_selection(by_arm[a],by_arm[b],dat,d,ii,a,b)
        p.update(overlap_pool_E3=len(cover[a]&cover[b]),selected_slot_matches=sum(x==y and x>=0 for x,y in
             zip(elected[a],elected[b],strict=True)) if a!='A1' and b!='A1' else None)
        joined.append(p)
        details.extend(dt)
    tab=[]
    for r,g in by_arm.items():
        counts=Counter((dat[i]['system'],str(dat[i]['cell_contents'])) for i in g)
        tab.extend(dict(method=r,system=sg,composition=c,n=n) for (sg,c),n in counts.items())
    table('composition/P69_selected_exact_formula.csv',tab)
    table('statistics/P69_selected_structure_detail.csv',full)
    table('composition/P69_common_support.csv',details)
    table('statistics/P69_selection_overlap.csv',joined)
    write('clustering/P69_pool_complete_link.json',dict(id=catalog,cluster=cl.tolist(),aliases=aliases,threshold=TH))
    write('statistics/P69_independent_audit.json',dict(pool=summary['POOL'],pool_measures=cat_clusters,methods=final,
          overlaps=joined,pool_sha=sha(path),source=PATHS([path,P69/'metrics/statistics.json',
                      P69/'manifests/reranking_selection_lock.json',*sorted((P69/'reranking').glob('R?.json'))]),
          eps='P69 previous selection-adjusted intervals remain archival, new values are fixed-pool descriptions',
          historical_cadd_exact_pairs=read(P69/'metrics/mechanism_gate.json')['primary'][0]['n']))
    print('P69 fixed pool audit',len(catalog),len(joined),flush=True)


def PATHS(files):
    return [dict(path=str(p),sha256=sha(p)) for p in files]


def p66_p68():
    book=[]
    sources=[]
    for file in sorted((P66/'metrics/cells').glob('*.json')):
        tags=file.stem.split('_')
        if len(tags)!=3 or tags[0] not in ('201','202','203') or tags[1] not in ('A2','A3'):continue
        j=read(file)
        ix=uniq(j['rows'],range(len(j['rows'])),lambda i:i)
        q=[j['rows'][i] for i in ix]
        v,ang=metric([i['geometry'] for i in q])
        np.fill_diagonal(v,0)
        s=np.mean(v,axis=1)*len(q)/max(len(q)-1,1)
        rr=[(a['raw_graph']['J_ratio'],ss,a['raw_graph']['nodes']) for ss,a in zip(s,q) if a.get('raw_graph') and
            a['raw_graph'].get('J_ratio') is not None]
        sel=np.asarray(rr,dtype=float)
        t=np.triu_indices(len(q),1)
        sd=dict(seed=int(tags[0]),method='BFS' if tags[1]=='A2' else 'TLS',decoder=tags[2],
               reasonable=sum(a['flags']['reasonable'] for a in j['rows']),unique=len(q),n=len(j['rows']),
               archived_E2_known=sum(a.get('graph_rep') is not None for a in q),E2_classes=len({a['graph_rep'] for a in q if a.get('graph_rep') is not None}),
               pair_distance=float(v[t].mean()),J_ratio=float(sel[:,0].mean()),covered=len(sel),
               locality_geometry_rho=float(spearmanr(sel[:,0],sel[:,1]).statistic),
               r_atom_count=float(spearmanr(sel[:,1],sel[:,2]).statistic))
        book.append(sd)
        sources.append(file)
    x=read(P68/'metrics/statistics.json')
    s=read(P68/'latent_analysis/interventions.json')['pairs']
    a=read(P68/'metrics/reconstruction_receipt.json')
    f=read(P68/'metrics/decision.json')
    metadata=dict(P66=book,P68=dict(paired_conditioned=x['comparisons']['A3−A2:C2']['conditioned'],
        latent_counterfactual=s['A3/repeated'],reconstruction=a,mechanism=f['mechanism']))
    sources.extend([P68/'metrics/statistics.json',P68/'latent_analysis/interventions.json',
                    P68/'metrics/reconstruction_receipt.json',P68/'metrics/decision.json'])
    table('statistics/P66_BFS_TLS_description.csv',book)
    write('statistics/P66_P68_supporting_evidence.json',metadata)
    write('source_audit/supporting_input_sha.json',PATHS(sources))
    print('P66 separate historical cells',len(book),flush=True)


if __name__=='__main__':
    cpu();warnings.filterwarnings('ignore')
    p69()
    p66_p68()
