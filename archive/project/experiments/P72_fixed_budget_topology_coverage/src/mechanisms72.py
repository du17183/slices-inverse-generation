"""Composition-group diagnostics, E2/E3 hierarchy, and an independent P69 check."""
from collections import defaultdict,Counter
import gzip
import json
import math
import numpy as np
from common72 import *
from budget72 import Data,counts,stats


def declared(row,vocab):
    """Recover the declared formula only when a complete header and element list are identifiable."""
    from pymatgen.core import Composition
    from constraints import State
    s=State(vocab)
    for k in row['token_ids']:
        token=vocab.itos[k]
        if token=='<':
            return None
        s.append(token)
        if s.phase=='unknown':return None
        if s.phase=='second':
            atoms=[t for t in s.words if t in vocab.elements]
            assert len(atoms)==s.n
            return Composition(Counter(atoms)).reduced_formula,s.n
    return None

def chemistry(d):
    from constraints import Grammar
    w=read(P71/'manifests/input_lock.json')['weights']
    vocab=Grammar(read(Path(next(iter(w.values()))['vocab']['path']))['stoi'])
    requests=defaultdict(Counter)
    parsed=Counter()
    with gzip.open(H/'historical_audit/P71_natural_generation.jsonl.gz','rt') as f:
        for line in f:
            q=json.loads(line)
            a=q['arm']
            label=declared(q,vocab)
            if label is not None:
                formula,n=label
                requests[a][('formula',formula)]+=1
                k=(q['task'],json.dumps(q['condition'],sort_keys=True,separators=(',',':')),q['target_system'],formula,int(n))
                requests[a][k]+=1
                parsed[a]+=1
    out={}
    tables=[]
    summary={}
    for mode in ('formula','strict'):
        b=defaultdict(lambda:{a:{'raw':[],'unique':[]} for a in ARMS})
        for a in ARMS:
            for part in ('reasonable','unique'):
                for i in d.inventory[a][part]:
                    r=d.rows[i]
                    f=r['formula']
                    k=('formula',f) if mode=='formula' else (*groupkey(r),f,r['n_nodes'],r['primitive_sites'])
                    b[k][a]['raw' if part=='reasonable' else 'unique'].append(i)
        rng=rng_for('comp_groups',mode)
        eligible=[]
        details=[]
        for v,x in sorted(b.items(),key=lambda q:str(q[0])):
            l={a:len(x[a]['unique']) for a in ARMS}
            n=min(l.values())
            k=v if mode=='formula' else v[:-1]
            # For strict keys the pre-generation cohort census knows declared n; primitive E3 n is an endpoint-only field.
            d0=dict(mode=mode,key=v,known_formula=v[-1] if mode=='formula' else v[3],shared=n>0,
                    minimum_eligible=n>=2,confirmatory_eligible=n>=5,
                    C0_declared_requests=requests['C0'][k],C2_declared_requests=requests['C2'][k])
            vals={}
            for a in ARMS:
                u=x[a]['unique']
                g,h,ef,_=counts(d.e2[u]) if u else (0,None,None,None)
                vals[a]=dict(unique=len(u),raw=len(x[a]['raw']),E2=g,entropy=h,effective=ef,
                             E2_per_unique=g/len(u) if u else None)
            d0.update({a+'_'+k:v for a in ARMS for k,v in vals[a].items()})
            if n>=2:
                deltas=[]
                for _ in range(500):
                    sel={a:rng.choice(x[a]['unique'],n,replace=False) for a in ARMS}
                    m={a:counts(d.e2[sel[a]]) for a in ARMS}
                    deltas.append([m['C2'][i]-m['C0'][i] for i in (0,1,2)])
                v0=np.mean(deltas,axis=0)
                d0.update(matched_n_each=n,delta_E2=float(v0[0]),delta_entropy=float(v0[1]),delta_effective=float(v0[2]))
                eligible.append(d0)
            details.append(d0)
            tables.append(d0)
        boots=[]
        if eligible:
            for rep in range(N):
                v=rng.integers(len(eligible),size=len(eligible))
                boots.append(dict(rep=rep,**{k:float(np.mean([eligible[i][k] for i in v]))
                              for k in ('delta_E2','delta_entropy','delta_effective')}))
        table(f'statistics/{mode}_composition_bootstrap.csv',boots or [dict(status='NOT AVAILABLE')])
        summary[mode]=dict(complete=len(details),shared=sum(x['shared'] for x in details),
            both2=len(eligible),both5=sum(x['confirmatory_eligible'] for x in details),
            num_structures=sum(x['matched_n_each'] for x in eligible),
            num_confirmatory=sum(x['matched_n_each'] for x in eligible if x['confirmatory_eligible']),
            intervals={k:stats([r[k] for r in boots]) for k in ('delta_E2','delta_entropy','delta_effective')},
            eligible_groups=eligible)
    table('composition/within_composition.csv',tables)
    hist=read(P71/'statistics/summary.json')['anchored_balanced']
    write('composition/coverage_summary.json',dict(natural=summary,pre_outcome_declared=parsed,
           anchor_reference=dict(eligible=len(hist['details']),point=hist['point'],bootstrap=hist['bootstrap'])))
    print('Composition and group bootstrap',[(k,z['shared'],z['both2'],z['both5']) for k,z in summary.items()],flush=True)

def graph_hierarchy(d):
    inv=d.inventory
    tuples=[]
    rs={}
    arm_groups={}
    for a in ARMS:
        raw=defaultdict(list)
        unique=defaultdict(list)
        for t,p in ((raw,'reasonable'),(unique,'unique')):
            for i in inv[a][p]:t[int(d.graph_ids[i])].append(i)
        arm_groups[a]=raw
        nu=[]
        for k,l in raw.items():
            physical=d.unique(l).tolist()
            formula=d.formula[l[0]]
            assert {d.formula[i] for i in l}=={formula}
            tuples.append(dict(arm=a,composition=formula,graph=k,raw_requests=len(l),
                in_global_E3_catalogue=len(unique.get(k,[])),within_E2_E3=len(physical),
                aliases=len(l)-len(physical),different_tapes=len({d.rows[i]['native_slices'] for i in l}),
                samples=[d.rows[i]['sample_id'] for i in l],physical_representatives=[d.rows[i]['sample_id'] for i in physical]))
            nu.append(len(physical))
        rs[a]=dict(E2_raw=len(raw),E2_catalogue=len(unique),E2_one_E3=nu.count(1),
                   E2_many_E3=sum(x>1 for x in nu),E3_mean=float(np.mean(nu)),E3_max=max(nu),
                   E2_repeat=1-len(raw)/len(inv[a]['reasonable']),
                   E3_repeat=1-len(inv[a]['unique'])/len(inv[a]['reasonable']))
    table('periodic_graph/E2_E3_hierarchy.csv',tuples)
    overlap=set(arm_groups['C0'])&set(arm_groups['C2'])
    repeated=[k for k in overlap if min(len(arm_groups[a][k]) for a in ARMS)>=2]
    with_two=[];matched_groups=[]
    for k in repeated:
        i,j=[d.unique(arm_groups[a][k]) for a in ARMS]
        ok=len(i)>=2 and len(j)>=2 and not np.any(d.one_way[np.ix_(i,j)])
        matched_groups.append(dict(E2=int(k),C0_requests=len(arm_groups['C0'][k]),C2_requests=len(arm_groups['C2'][k]),
                                   C0_E3=len(i),C2_E3=len(j),eligible=ok))
        if ok:
            x,y=[d.metrics(z) for z in (i,j)]
            with_two.append(dict(E2=int(k),pair=y['pair']-x['pair'],nearest=y['nearest']-x['nearest']))
    bootstrap=[]
    if with_two:
        rng=rng_for('graph_group')
        for t in range(N):
            r=rng.integers(len(with_two),size=len(with_two))
            bootstrap.append(dict(rep=t,pair=float(np.mean([with_two[i]['pair'] for i in r])),
                                  nearest=float(np.mean([with_two[i]['nearest'] for i in r]))))
    table('statistics/E2_group_bootstrap.csv',bootstrap or [dict(status='NOT AVAILABLE')])
    historical=read(P71/'periodic_graph/same_E2_geometry.json')['natural']
    rep=read(P71/'reconstruction/randomness_summary.json')
    write('periodic_graph/hierarchy_summary.json',dict(arms=rs,common=len(overlap),raw_common_repeated=len(repeated),
          repeated=matched_groups,eligible_distinct=len(with_two),
          intervals={k:stats([r[k] for r in bootstrap]) for k in ('pair','nearest')},
          historical_strict=historical['eligible'],
          repeat_reconstruction=dict(n=sum(r['planned'] for r in rep['rows']),
                 full=sum(r['full'] for r in rep['rows']),tapes=len(rep['rows']),
                 tapes_multiple_E3=sum(r['n_E3']>1 for r in rep['rows']))))

def sources(d):
    all_rows=[]
    whole={}
    original=read(P71/'statistics/C2_additions_against_C0.json')['classification']
    for s in d.scopes:
        count=Counter()
        for i in d.inventory['C2']['unique']:
            z=d.rows[i]
            category=d.source_codes[i,s]
            count[category]+=1
            all_rows.append(dict(scope=s,sample_id=z['sample_id'],composition=z['formula'],E2=z['E2_group'],category=category))
        whole[s]=dict(count)
    table('structure_identity/C2_membership_vs_C0.csv',all_rows)
    hist=read(P71/'statistics/natural_admission.json')['mixture']
    added=set(hist['C2']['exclusive_sample_ids'])
    expect={s:dict(Counter(r['category'] for r in all_rows if r['scope']==s and r['sample_id'] in added))
            for s in d.scopes}
    assert expect==original
    r,u=[len(d.inventory[a]['reasonable']) for a in ARMS]
    d0,d2=[len(d.inventory[a]['unique']) for a in ARMS]
    retention=(d0/r,d2/u)
    write('historical_audit/coverage_decomposition.json',dict(P71_added=expect,whole_C2=whole,
          scope_original='747 E3 representatives in C2 outside the common-success E3 catalogue',
          scope_complete='all 1237 C2 global E3 representatives versus all or matching C0 available endpoints',
          midpoint_valid_count=(u-r)*sum(retention)/2,midpoint_unique_retention=(retention[1]-retention[0])*(r+u)/2,
          unique_retention=retention,E2_given_E3=[1,1],unit='number of E2 in 1500 requests'))

def p69():
    z=read(P69/'metrics/cells/POOL_C2.json')['rows']
    selected={f'R{i}':read(P69/f'reranking/R{i}.json')['selected'] for i in range(5)}
    adjacency=defaultdict(set)
    for i,record in enumerate(z):
        for j in record['assoc']:
            adjacency[i].add(j)
            adjacency[j].add(i)
    pools={}
    for label,ix in selected.items():
        eligible={i for i in ix if i>=0 and z[i]['novel'] and z[i]['geometry'] is not None}
        out=[]
        seen=set()
        for i in sorted(eligible,key=lambda i:(z[i]['slot'],z[i]['draw'])):
            if not seen.intersection(adjacency[i]):
                out.append(i)
                seen.add(i)
        pools[label]=out
    actual=[len(v) for v in pools.values()]
    assert actual==[498,486,498,499,499],actual
    b=min(map(len,pools.values()))
    from geometry38 import metric
    details=[]
    outcomes=[]
    rng=rng_for('P69_fixed_pool')
    for a,ids in pools.items():
        sel=[z[i] for i in ids]
        dm=metric([x['geometry'] for x in sel])[0]
        points=[]
        for i in range(N):
            sample=rng.choice(len(sel),b,replace=False)
            keep=[sel[i] for i in sample]
            k=len({q['graph_rep'] for q in keep if q['graph_rep'] is not None and not q['graph_unknown']})
            pair=float((dm[np.ix_(sample,sample)].sum()-np.trace(dm[np.ix_(sample,sample)]))/(b*(b-1)))
            points.append(dict(arm=a,rep=i,E3=b,E2=k,composition=len({x['formula'] for x in keep}),
                  strict=sum(x['novel']['strict'] for x in keep),expanded=sum(x['novel']['expanded'] for x in keep),geometry=pair,
                  unknown_E2=sum(bool(q['graph_unknown']) or q['graph_rep'] is None for q in keep)))
        outcomes.extend(points)
        details.append(dict(arm=a,full=len(sel),B=b,stats={k:stats([x[k] for x in points]) for k in points[0]
                        if k not in ('arm','rep')}))
    table('fixed_budget/P69_independent_draws.csv',outcomes)
    write('fixed_budget/P69_independent_summary.json',dict(B=b,methods=details,
        source='P69 exact previously certified (deduplicated-edge domain) E2 reps; archived selection lists.'))
    print('P69 independent common E3 budget',b,flush=True)

def families(d):
    from scipy.stats import hypergeom
    fields=('family','n_nodes','degree_signature','mode_shift_dimension','parallel_extra',
            'loop_count','component_count','local_signature')
    data=[]
    for field in fields:
        c={}
        for a in ARMS:
            c[a]=Counter(json.dumps(d.feat[i][field],separators=(',',':')) for i in d.inventory[a]['unique'])
        for v in sorted(set(c['C0'])|set(c['C2'])):
            p0=c['C0'][v]/492
            p2=c['C2'][v]/1237
            ci=hypergeom.ppf([.025,.975],1237,c['C2'][v],492)/492
            data.append(dict(field=field,label=v,count_C0=c['C0'][v],count_C2=c['C2'][v],
                     freq_C0=p0,freq_C2=p2,delta=p2-p0,finite_delta_low=float(ci[0]-p0),
                     finite_delta_high=float(ci[1]-p0)))
    table('periodic_graph/descriptor_distribution.csv',data)


def main():
    cpu()
    d=Data()
    chemistry(d)
    graph_hierarchy(d)
    sources(d)
    families(d)
    p69()

if __name__=='__main__':main()
