"""Reproduce P62 bytewise views, check the native interpretation, and lock P66."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import time
import warnings
import numpy as np
from p66 import *
from serialize62 import build,dependencies,certificate,BOS,EOS,G,read_events
from reference65 import raw_references
from data45 import START,START_SHA

P27=E/'P27_pretrain_transfer'
VIEWS=dict(A0='A0',A1='A1',A2='BFS',A3='BFS_TLS')

def quantile(x,q):
    return float(np.quantile(x,q)) if x else None

def certify(j):
    split,orig,archive,cif= j
    from pymatgen.core import Structure
    from slices.core import SLICES
    warnings.filterwarnings('ignore',module='pymatgen')
    m=object.__new__(SLICES)
    start=time.monotonic()
    r=build({k:orig[k] for k in ('group','energy','system')}|dict(ids=orig['A0']))
    all_seconds=time.monotonic()-start
    assert r==archive,(split,r['group'])
    fixed,edge_certificate=certificate(orig['A0'])
    e=[t for t in read_events(orig['A0']) if t[1]=='EDGE']
    links,incident=dependencies(e)
    g=[t for t in read_events(orig['A0']) if t[1]=='NODE']
    decl={a[5][0]:a[2] for a in g}
    s=Structure.from_str(cif,fmt='cif')
    formula=Counter(q[5][1] for q in g)
    assert formula==s.composition.get_el_amt_dict(),(r['group'],formula,s.formula)
    result=[]; details={}
    for label,tag in VIEWS.items():
        v=r['views'][tag]; seq=v['ids']
        assert seq==orig[label] and certificate(seq)==(fixed,edge_certificate) and len(seq)==len(orig['A0'])
        before=time.monotonic()
        if label=='A0':
            order=list(range(len(e)))
        elif label=='A1': order=v['order']
        elif label=='A2':
            from serialize62 import traverse
            order=traverse(links,e,'BFS')
        else:
            from serialize62 import traverse,optimize
            order=optimize(traverse(links,e,'BFS'),links)[0]
        secs=time.monotonic()-before
        assert order==v['order']
        text=' '.join(G.itos[t] for t in seq[1:-1])
        m.from_SLICES(text,strategy=4,fix_duplicate_edge=True)
        native=dict(symbols=list(m.atom_symbols),spacegroup=m.space_group_num,voltage=list(
                    tuple(map(int,(u,v,*t))) for (u,v),t in zip(m.edge_indices,m.to_jimages,strict=True)))
        ro=read_events(seq)
        references=[(t[2]+col-decl[t[5][col]],len(incident[t[5][col]]))
                    for t in ro if t[1]=='EDGE' for col in (0,1)]
        index={v:i for i,v in enumerate(v['order'])}
        ev=[abs(index[u]-index[w]) for u,ln in enumerate(links) for w in ln if u<w]
        maxdist=max((a for a,b in references),default=0)
        metrics=dict(split=split,group=r['group'],arm=label,nodes=len(g),edges=len(e),tokens=len(seq)-1,
                     system=r['system'],formula=s.composition.reduced_formula,self_loops=sum(t[5][0]==t[5][1] for t in e),
                     repeated_edge_events=sum(x-1 for x in edge_certificate.values()),
                     same_uv_parallel=sum(x-1 for x in Counter(tuple(sorted(t[5][:2])) for t in e).values()),
                     **v['locality'],median_gap=quantile(ev,.5),p95_gap=quantile(ev,.95),
                     c2_pass=v['c2'] is None,sort_s=secs,ref_n=len(references),ref_max=maxdist,
                     **{f'ref_{n}':sum(a>=n for a,b in references) for n in (128,256,384)})
        for k,n in [('1',lambda d:d==1),('2_3',lambda d:2<=d<=3),('4_7',lambda d:4<=d<=7),('8plus',lambda d:d>=8)]:
            rg=[a for a,d in references if n(d)]
            metrics.update({f'degree_{k}_n':len(rg),f'degree_{k}_mean':sum(rg)/len(rg) if rg else None,
                f'degree_{k}_128':sum(a>=128 for a in rg)})
        details[label]=dict(ids=seq,order=v['order'],dependency_gaps=ev,references=references,native=native,c2_issue=v['c2'])
        result.append(metrics)
    orig_native=details['A0']['native']
    if not all(d['native']==orig_native for d in details.values()):
        raise ValueError(f"Native directed graph not equivalent for {r['group']}")
    if not all(v['c2_pass'] for v in result):
        raise ValueError(f"Frozen C2 did not accept {r['group']}")
    return result,dict(group=r['group'],orbit=r['orbit'],dependency=[sorted(a) for a in links],
         original_directed_edge_multiset=[(list(k),n) for k,n in sorted(edge_certificate.items())],
         fixed_declarations=fixed,views=details,search=r['search']['BFS'],shared_build_s=all_seconds)

def roster(val,n,s):
    sel=sorted(val,key=lambda q:sid('formal condition',s,q['group']))[:n//4]
    r=[]
    for x in sel:
        for _ in range(4):
            i=len(r)
            r.append(dict(candidate_id=i,request_id=f'P66-{s}-{i:04d}',crystal_group=x['group'],
                target_system=x['system'].lower(),condition=dict(formation_energy_per_atom=TARGET),
                block=i//GBATCH,sampling_seed=sid('formal sample',s,i//GBATCH)%2**32))
    assert len(r)==n and len({q['sampling_seed'] for q in r})==n//GBATCH
    return r

def main():
    host()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    p62lock=read(P62/'manifests/data_lock.json')
    assert p62lock['traversal']=='BFS' and sha(START)==p62lock['start_sha']==START_SHA
    assert sha(P62/'src/serialize62.py')==read(P62/'configs/formal_lock.json')['hashes']['src/serialize62.py']
    data={}; fsrc={}; loc=[]
    from collections import defaultdict
    from concurrent.futures import ProcessPoolExecutor
    start=time.monotonic()
    scope={'train':1847,'val':238,'test':238}
    bank=raw_references()
    archive65=rows(P65/'reference_library/reference_manifest.csv')
    for x in archive65:
        k=x['group']
        assert bank[k]['cif_sha']==x['cif_sha'] and bank[k]['collection']==x['collection']
    assert len(bank)==len(archive65)==23583
    archive26=E/'P26_dataset_reconstruction/reports/P26_dataset_A_manifest.csv'
    cif={x['Group_ID']:x['CIF'] for x in rows(archive26)}
    libc=[]
    for q in archive65:
        x=dict(q)
        exposure=q['collection']=='supervised'
        x.update(training_exposure=exposure,initial_P14_P17=exposure,
                 P66_finetune=q['eligible']=='True' and exposure,
                 other_model_only=not exposure,validation=False,test=False)
        libc.append(x)
    table('manifests/reference_library.csv',libc)
    allids=set(); orbits={}; exposure=[]
    for phase,n in scope.items():
        f=P62/f'equivalent_views/{phase}.json'
        z=P62/f'serialization/{phase}.json'
        t=P27/f'data_manifest/A_{phase}.csv'
        assert sha(f)==p62lock['view_hashes'][phase] and sha(z)==p62lock['raw_order_hashes'][phase]
        assert sha(t)==p62lock['source_hashes'][str(t)]
        raw=read(f); archived=read(z); data[phase]=raw
        input_ids={r['Group_ID'] for r in rows(t)}
        assert n==len(raw)==len(archived) and input_ids=={r['group'] for r in raw}
        assert allids.isdisjoint(input_ids); allids|=input_ids
        for q in raw:
            assert orbits.setdefault(q['orbit'],phase)==phase
            exposure.append(dict(group=q['group'],split=phase,periodic_orbit=q['orbit'],
                local_initial_training=q['group'] in bank and bank[q['group']]['collection']=='supervised',
                p66_finetune=(phase=='train'),condition_use=phase=='val'))
        write(f'serialization/{phase}_views.json',raw)
        for path in (f,z,t): fsrc[str(path)]=sha(path)
        with ProcessPoolExecutor(max_workers=24) as executor:
            tasks=((phase,a,b,cif[a['group']]) for a,b in zip(raw,archived,strict=True))
            stats=[]; details=[]
            for a,b in executor.map(certify,tasks,chunksize=8):
                stats.extend(a);details.append(b)
        write(f'serialization/{phase}_certificates.json',details)
        loc+=stats
        print(phase,n,'complete', flush=True)
    assert set(x['group'] for x in libc if x['P66_finetune'])=={x['group'] for x in data['train']}
    table('manifests/data_exposure.csv',exposure)
    table('metrics/locality_per_structure.csv',loc)
    sch={}
    for s in SEEDS:
        rng=np.random.default_rng(sid('train crystal order',s))
        n=len(data['train'])
        tape=np.concatenate([rng.permutation(n) for _ in range((2000*BATCH+n-1)//n)])[:2000*BATCH].reshape(2000,BATCH)
        p=H/f'manifests/batch_{s}.npy';np.save(p,tape)
        exposed=2*sum(len(data['train'][int(i)]['A0'])-1 for i in tape.flat)
        padded=sum(2*BATCH*max(len(data['train'][int(i)]['A0'])-1 for i in q) for q in tape)
        sch[s]=dict(batch_sha=sha(p),updates=2000,effective_tokens=exposed,padded_tokens=padded,group_exposure=tape.size,
            torch_cpu_seed=sid('training CPU',s),torch_dropout_seed=sid('training dropout',s),path=str(p))
        for count in (300,500):
            write(f'manifests/requests_{s}_{count}.json',roster(data['val'],count,s))
    for path in [P65/'reference_library/reference_manifest.csv',P65/'reference_library/exposure_summary.json',
        P65/'SHA256SUMS',P62/'src/serialize62.py',P62/'src/train62.py',P62/'src/loss62.py',P62/'configs/formal_lock.json',START,
        E/'P30_constrained_curriculum/src/mask30.py',E/'P30_constrained_curriculum/src/sample30.py',
        E/'P43_structured_sequence_research/scripts/event43.py',ROOT/'scripts/evaluate.py']:
        fsrc[str(path)]=sha(path)
    lock=dict(sources=fsrc,init=str(START),init_sha=START_SHA,seed=sch,counts=scope,max_gpu_s=MAX_GPU_S,
        arm={'A0':'A0+A0','A1':'A0+A1','A2':'BFS+BFS','A3':'BFS_TLS+BFS_TLS'},
        local_files={str(p.relative_to(H)):sha(p) for p in [*(H/'serialization').glob('*views.json'),
          *(H/'manifests').glob('requests_*.json'),H/'manifests/reference_library.csv',H/'reports/P66_preregistered_analysis.md']},
        elapsed_cpu_sort_audit_s=time.monotonic()-start,reference=dict(primary=1903,old=1903,expanded=23583))
    write('manifests/input_lock.json', lock)
    print('P66 frozen',scope,'exposure',sch,flush=True)

if __name__=='__main__':main()
