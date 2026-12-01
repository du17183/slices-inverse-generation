"""Evaluate conditional partial graph to 3D predictive validity on frozen structures."""
from collections import defaultdict
from functools import lru_cache
import gzip
import itertools
import math
import warnings
import numpy as np
from scipy.stats import spearmanr,pearsonr
from pymatgen.core import Structure
from p69 import *
from partial69 import decode_graph,cut,similarity,Partial,legality,event_scores
from geometry38 import metric,profile
from event43 import BOS,EOS,G
from mask30 import Masks

Q=(.25,.5,.75,1.)
P43=E/'P43_structured_sequence_research'
AUDIT=[]


def archive(path):
    AUDIT.append(dict(path=str(path),sha=sha(path)))
    return read(path)


@lru_cache(maxsize=6500)
def ft(g,k):
    return cut(g,k).feature()


def ncut(g,q):
    return max(1,math.ceil(len(g.edges)*q))


def element_counts(st):
    return tuple(sorted((el,int(v)) for el,v in st.composition.get_el_amt_dict().items()))


def correlate(x,y,cc=None,nboot=600,tag=''):
    a,b=np.asarray(x),np.asarray(y)
    if len(a)<3 or np.ptp(a)==0 or np.ptp(b)==0:
        return dict(n=len(a),rho=None,pearson=None,ci95=None)
    rank=spearmanr(a,b).statistic
    linear=pearsonr(a,b).statistic
    out=dict(n=len(a),rho=float(rank),pearson=float(linear),ci95=None)
    if cc is not None:
        rr=np.random.default_rng(sid('cpu-bootstrap',tag))
        bag=defaultdict(list)
        for i,k in enumerate(cc):bag[k].append(i)
        v=list(bag.values())
        out['groups']=len(v)
        if len(v)>=4:
            results=[]
            for _ in range(nboot):
                take=[i for j in rr.integers(0,len(v),len(v)) for i in v[j]]
                if np.ptp(a[take]) and np.ptp(b[take]):
                    results.append(spearmanr(a[take],b[take]).statistic)
            if results:out['ci95']=np.quantile(results,[.025,.975]).tolist()
    return out


def read_known():
    cell=defaultdict(list)
    failures=Counter()
    invariances=Counter()
    prof_asset=P43/'processed/event_sequences/A_val.jsonl.gz'
    AUDIT.append(dict(path=str(prof_asset),sha=sha(prof_asset)))
    with gzip.open(prof_asset,'rt') as f:
        old={r['group']:r['ids'] for r in map(json.loads,f)}
    snapshots=[]
    masks=Masks(G)
    for r in archive(P67/'serialization/val_tokens.json'):
        assert r['B0']==old[r['group']]
        g=decode_graph(r['B0']); alternate=decode_graph(r['B5'])
        outcomes=[read(P67/f"reconstruction/validation/{r['group']}/{k}/outcome.json") for k in ('B0','B5')]
        p0,p1=[Path(q['evidence_dir'])/q['structure_json'] if q.get('structure_json') else None for q in outcomes]
        if not (p0 and outcomes[0]['reasonable'] and p0.is_file()):
            failures['P67 original geometry unavailable']+=1
            continue
        st=Structure.from_dict(read(p0))
        arr=profile(st)
        cell['P67_B0'].append(dict(id=r['group'],system=r['system'],target_bin=round(r['energy']/.35),
             comp=element_counts(st),feature=arr,g=g,source=str(p0),
             source_sha=sha(p0),ids=r['B0']))
        a=list(legality(r['B0'],masks))
        b=list(legality(r['B5'],masks))
        invariances['P43_P67_matched_rows']+=1
        invariances['native_C2_tokens']+=len(a)+len(b)
        order=np.random.default_rng(sid('permutation',r['group'])).permutation(len(g.elements))
        rev=tuple((v,u,tuple(-x for x in t)) for u,v,t in reversed(g.edges))
        full=Partial(g.elements,rev).reindex(order)
        assert full.feature()==g.feature()
        invariances['full_permutation_edge_reversal']+=1
        vals=[]
        for q in Q:
            n=min(ncut(g,q),ncut(alternate,q))
            original=cut(g,n)
            changed=g.edges[:n]+tuple(reversed(g.edges[n:]))
            assert ft(g,n)==ft(Partial(g.elements,changed),n)
            assert original.feature()==original.reindex(order).feature()
            invariances['prefix_suffix_and_node_permutation']+=1
            vals.append(similarity(ft(g,n),ft(alternate,n)))
        if p1 and outcomes[1]['reasonable'] and p1.is_file():
            a=profile(Structure.from_dict(read(p1)))
            d,_=metric([arr],[a])
            snapshots.append(dict(id=r['group'],same_periodic_graph=True,distance=float(d[0][0]),
                                  **{f'sim_{int(100*q)}':v for q,v in zip(Q,vals)}))
    for path in sorted((P66/'metrics/cells').glob('*_C2.json')):
        if path.stem.rsplit('_',2)[1] not in ('F','T12'):continue
        data=archive(path)
        for z in data['rows']:
            if not (z.get('geometry') and z.get('structure') and z.get('novel') and not z.get('assoc')):continue
            raw=read(z['json_path'])
            st=Structure.from_dict(read(z['structure']))
            try:
                ids=[BOS,*raw['token_ids'][:z['eos']+1]]
                g=decode_graph(ids)
                a=list(legality(ids,masks))
            except ValueError as e:
                failures[f'P66 frozen replay {str(e)[:120]}']+=1
                continue
            invariances['P66_C2_replays']+=1
            invariances['native_C2_tokens']+=len(a)
            c=raw['condition']['formation_energy_per_atom']
            cell[path.stem].append(dict(id=z['id'],system=raw['target_system'],target_bin=c,comp=element_counts(st),
                 g=g,feature=z['geometry'],source=z['structure'],source_sha=z['cif_sha'],ids=ids))
    write('source_audit/mechanism_inputs.json',AUDIT)
    table('partial_graph/P67_B0_B5_order_sensitivity.csv',snapshots)
    return cell,failures,invariances


def choose(rows_,restrict):
    buckets=defaultdict(list)
    for x in rows_:
        tag=(x['system'],x['target_bin'],len(x['g'].elements))
        if restrict:tag+=x['comp'],
        buckets[tag].append(x)
    for key,v in sorted(buckets.items(),key=lambda x:repr(x[0])):
        # Disjoint physical pairs within a stratum.
        v=sorted(v,key=lambda r:sid('audit-pair',restrict,r['id']))
        for a,b in zip(v[::2],v[1::2]):
            yield key,a,b


def pairs(archive_):
    out=[]
    for name,seq in archive_.items():
        for matched in (True,False):
            for key,a,b in choose(seq,matched):
                g1,g2=a['g'],b['g']
                d,_=metric([a['feature']],[b['feature']])
                for q in Q:
                    i,j=ncut(g1,q),ncut(g2,q)
                    n=min(i,j)
                    gap=abs(i-j)
                    out.append(dict(cohort=name,family='P67' if name.startswith('P67') else 'P66',
                       matched=matched,system=a['system'],target=a['target_bin'],N=len(g1.elements),
                       a=a['id'],b=b['id'],species=str(key[-1]) if matched else '',
                       a_geom=a['source'],b_geom=b['source'],a_sha=a['source_sha'],b_sha=b['source_sha'],
                       unique_pair=markerpair(name,key,a,b),boot_group=repr((name,key)),
                       q=q,edges_left=i,edges_right=j,common=n,gap=gap,D3=float(d[0][0]),
                       D_exact=1-similarity(ft(g1,n),ft(g2,n)),D_relative=1-similarity(ft(g1,i),ft(g2,j))))
    return out


def markerpair(name,key,a,b):
    return str(sid(name,repr(key),a['id'],b['id']))


def analyse(pp,f,IV):
    records=[]
    selected=[]
    for family in ('P66','P67'):
        for same in (True,False):
            for q in Q:
                xx=[r for r in pp if r['family']==family and r['q']==q and r['matched']==same]
                for ftr in ('D_exact','D_relative'):
                    zz=correlate([a[ftr] for a in xx],[a['D3'] for a in xx],[a['boot_group'] for a in xx],tag=(family,same,q,ftr))
                    d=dict(family=family,matched=same,q=q,feature=ftr,**zz)
                    records.append(d)
                    if ftr=='D_exact' and family=='P66' and same and q<1:selected.append(d)
                for tag,key in [('system','system'),('size','N'),('cohort','cohort'),('composition','species')]:
                    groups=defaultdict(list)
                    for a in xx:
                        value=(str(a[key]) if tag!='size' else str((int(a[key])-1)//5*5+1)) 
                        groups[value].append(a)
                    for key,v in groups.items():
                        z=correlate([a['D_exact'] for a in v],[a['D3'] for a in v])
                        records.append(dict(family=family,matched=same,q=q,feature='D_exact',stratum=tag,level=key,**z))
    passed=[x['q'] for x in selected if x['n']>=30 and x['rho'] is not None and x['rho']>=.20
                    and x['ci95'] is not None and x['ci95'][0]>0]
    result=dict(status='PASS' if len(passed)>=2 else 'STOP',passed_progress=passed,
                primary=selected,sizes=dict(IV),excluded=dict(f),
                timing_s=0)
    table('partial_graph/correlations.csv',records)
    return result


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    warnings.filterwarnings('ignore')
    started=time.monotonic()
    arc,fail,iv=read_known()
    pp=pairs(arc)
    table('partial_graph/historical_pairs.csv',pp)
    with gzip.open(H/'partial_graph/snapshots.jsonl.gz','wt') as fh:
        for name,seq in arc.items():
            for x in seq:
                g=x['g']
                payload=dict(source=x['source'],source_sha=x['source_sha'],cohort=name,id=x['id'],elements=g.elements,
                             edges=g.edges,quartiles=[dict(q=q,k=ncut(g,q),fp=ft(g,ncut(g,q))) for q in Q])
                fh.write(json.dumps(payload)+'\n')
    out=analyse(pp,fail,iv)
    out.update(timing_s=time.monotonic()-started,archive_n={k:len(v) for k,v in arc.items()})
    write('metrics/mechanism_gate.json',out)
    print(out,flush=True)

if __name__=='__main__':main()
