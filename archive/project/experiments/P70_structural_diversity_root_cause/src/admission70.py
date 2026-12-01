"""Decompose pooled C2 distances by paired endpoint-admission status."""
from collections import Counter
import numpy as np
from p70 import *
from stats70 import ps,summarize_counts

def main():
    cpu()
    z=read('geometry/catalogue_index.json')
    p=np.load(H/'geometry/frozen_distances.npz',allow_pickle=False)
    dd,raw,E3,EG,E2=[p[x] for x in ('distance','components','E3','E3_unknown','E2')]
    src={r['sample_id']:r for a in ('C0','C2') for r in read(f'manifests/P30_{a}_original_requests.json')}
    rows_all=read('structures/P30_response_records.json')
    request={(r['group'],r['slot']):r for r in rows_all if r['arm']=='C0'}
    reference={(r['group'],r['slot']):i for i,r in enumerate(z) if r['arm']=='C0'}
    c2={(r['group'],r['slot']):i for i,r in enumerate(z) if r['arm']=='C2'}
    # The E3 catalogue representative order is unchanged.
    C2_unique=[]
    for i in sorted(c2.values()):
        if not (E3[i,C2_unique].any() or EG[i,C2_unique].any()):C2_unique.append(i)
    common0,common2,paired,aliases=[],[],[],[]
    for k in sorted(reference.keys()&c2.keys()):
        i,j=reference[k],c2[k]
        equivalent=[s for s in C2_unique if E3[j,s]]
        owner=j if j in C2_unique else min(equivalent)
        if owner!=j: aliases.append(dict(source=z[j]['sample_id'],globally_retained=z[owner]['sample_id']))

        r=src[z[i]['sample_id']];t=src[z[j]['sample_id']]
        common0.append(i);common2.append(owner)
        paired.append(dict(block=k[0],slot=k[1],C0=r['sample_id'],C2=t['sample_id'],
                          identical_tape=r['token_ids']==t['token_ids'],same_formula=z[i]['formula']==z[j]['formula'],
                          same_n=z[i]['n_atoms']==z[j]['n_atoms'],e3=bool(E3[i,j]),
                          e3_unknown=bool(EG[i,j]),e2=int(E2[i,j]),pair_distance=float(dd[i,j])))
    common0=np.asarray(common0,dtype=int);common2=np.asarray(sorted(set(common2)),dtype=int)
    c2only=np.array(sorted(set(C2_unique)-set(common2)),dtype=int)
    assert len(common2)+len(c2only)==len(C2_unique)
    def summarize(i,j,name,in_group):
        if in_group:
            a,b=np.triu_indices(len(i),1)
            s,t=i[a],i[b]
        else:
            s,t=np.repeat(i,len(j)),np.tile(j,len(i))
        m=dd[s,t]
        return dict(part=name,pairs=len(m),mean=float(m.mean()),rdf=float(raw[0,s,t].mean()),
                    element=float(raw[1,s,t].mean()),volume=float(raw[2,s,t].mean()))
    ss=[summarize(common2,common2,'retained_retained',True),summarize(common2,c2only,'retained_extra',False),
        summarize(c2only,c2only,'extra_extra',True)]
    n0=sum(c['pairs'] for c in ss)
    for r in ss:r['fraction']=r['pairs']/n0
    v=sum(a['mean']*a['fraction'] for a in ss)
    original=read('statistics/P30_analysis.json')
    assert abs(v-original['arms']['C2']['pair'])<1e-12
    base=original['arms']['C0']
    t2=original['arms']['C2']
    wt=[.75,.15,.10]
    part=[(b-a)*w for a,b,w in zip(base['components'],t2['components'],wt,strict=True)]
    # Midpoint decomposition of D=C_diff + p_same*(D_same-D_diff).
    # Both conditional mass and means are observed only descriptively.
    gg=[]
    for a in (base,t2):
        y=a['d_geometry']
        p0=y['same_formula']['occupancy']
        gg.append((p0,y['same_formula']['mean'],y['different_formula']['mean']))
    (p0,m0,d0),(p1,m1,d1)=gg
    wp=(p0+p1)*.5
    comp=dict(within_same=wp*(m1-m0),within_different=(1-wp)*(d1-d0),
              weight_change=(p1-p0)*((m0+m1-d0-d1)*.5))
    assert abs(sum(comp.values())-(t2['pair']-base['pair']))<1e-12
    fails=Counter(request[(z[i]['group'],z[i]['slot'])]['status'] for i in c2only)
    cohorts={}
    for tag,ids in [('C0_shared',common0),('C2_shared',common2),('C2_extra_unique',c2only)]:
        cohorts[tag]=dict(n=len(ids),atoms=ps([z[i]['n_atoms'] for i in ids]),
            expanded_matches=sum(any(z[i]['matches'].values()) for i in ids),
            composition=summarize_counts([z[i]['formula'] for i in ids]),n_graph_classes=len(
                    {z[i]['graph_family'] for i in ids if z[i]['graph_family'] is not None}),
            records=[z[i]['sample_id'] for i in ids])
    table('geometry/paired_success_endpoints.csv',paired)
    table('geometry/admission_mixture.csv',ss)
    write('statistics/admission_decomposition.json',dict(pairs=ss,retained=len(paired),C2_only_unique=len(c2only),
        optional_all_reasonable_added=original['arms']['C2']['counts']['reasonable']-len(paired),
        identical_tapes=sum(x['identical_tape'] for x in paired),same_formula=sum(x['same_formula'] for x in paired),
        same_n=sum(x['same_n'] for x in paired),E3=sum(x['e3'] for x in paired),E2=sum(x['e2']==1 for x in paired),
        exact_success_delta=original['same_success']['C2']['pair']-original['same_success']['C0']['pair'],
        recomposed=v,component_diff=dict(RDF=part[0],elements=part[1],volume=part[2]),mixture=comp,
        cohorts=cohorts,C0_counterpart_failure=fails,representative_aliases=aliases))
    print('P70 endpoint-admission mixture:',len(paired),len(c2only),v,flush=True)

if __name__=='__main__':main()
