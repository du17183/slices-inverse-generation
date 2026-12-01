"""Read frozen endpoints, certify graph and structure matches, and cache distances."""
import gzip
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import combinations
import math
import signal
import time
import warnings

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from common71 import *
from geometry38 import profile,metric
from graph65 import Graph,equivalent

META=[]
STRUCTS=[]
GRAPHS=[]
REFS={}
CANDIDATE_BUCKETS={}
NORMAL_GRAPHS=[]
NORMAL_BUCKETS={}

def expired(*_):raise TimeoutError('15-second structure comparison limit')

def guarded(f,*a):
    old=signal.signal(signal.SIGALRM,expired)
    signal.setitimer(signal.ITIMER_REAL,15)
    try:return f(*a),None
    except Exception as e:return None,f'{type(e).__name__}: {e}'
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        signal.signal(signal.SIGALRM,old)

def frozen_pair(a,b):
    m=StructureMatcher(**MATCH)
    first=m.fit(a,b)
    second=m.fit(b,a)
    return int(first and second),bool(first!=second)

def directed_voltage(text):
    from slices.core import SLICES
    a=object.__new__(SLICES)
    a.from_SLICES(text,strategy=4,fix_duplicate_edge=False)
    raw=[(int(i),int(j),tuple(map(int,v))) for (i,j),v in
         zip(a.edge_indices,a.to_jimages,strict=True)]
    # Reverse only for canonical orientation. Retain each multigraph edge instance.
    bundles=tuple(sorted(min((i,j,t),(j,i,tuple(-x for x in t))) for i,j,t in raw))
    return Graph(tuple(a.atom_symbols),bundles),raw

def e3_bucket(ids):
    out=[]
    for i,j in combinations(ids,2):
        v,e=guarded(frozen_pair,STRUCTS[i],STRUCTS[j])
        out.append((i,j,-1 if e else v[0],False if e else v[1],e))
    return out

def e2_bucket(job):
    ids,normalize=job
    graphs=NORMAL_GRAPHS if normalize else GRAPHS
    out=[]
    for i,j in combinations(ids,2):
        a,b=graphs[i],graphs[j]
        if a==b:
            out.append((i,j,1,'native exact ordered multigraph match',None))
            continue
        r,e=guarded(equivalent,a,b)
        flag=-1 if e or r.verdict=='UNKNOWN' else int(r.verdict=='EQUAL')
        out.append((i,j,flag,vars(r) if r is not None else None,e))
    return out

@lru_cache(maxsize=256)
def ref_cif(text):return Structure.from_str(text,fmt='cif')

def ref_one(i):
    a=STRUCTS[i]
    hits={}
    unknown={}
    for k in ('supervised','external'):
        hit=None
        attempts=[]
        for j in REFS.get((META[i]['formula'],k),()):
            try:b=ref_cif(j['cif'])
            except Exception as exc:
                attempts.append([j['group'],repr(exc)]);continue
            val,e=guarded(frozen_pair,a,b)
            if e or val[1]:attempts.append([j['group'],e or 'one-way match'])
            if val is not None and val[0]:
                hit=j['group'];break
        hits[k]=hit
        unknown[k]=attempts
    return i,hits,unknown

def refs(formulas):
    from reference65 import raw_references
    bank=raw_references()
    frozen={r['group']:r for r in rows(P70/'manifests/reference_library.csv')}
    tally=Counter()
    assert len(bank)==len(frozen)==23583
    for k,r in bank.items():
        q=frozen[k]
        assert r['cif_sha']==q['cif_sha'] and r['collection']==q['collection']
        tally[r['collection']]+=1
        if r['formula'] in formulas:
            REFS.setdefault((r['formula'],r['collection']),[]).append(r)
    return tally

def graph_classes(e2,graphs,buckets):
    n=len(graphs)
    root=list(range(n))
    def find(i):
        while i!=root[i]:
            root[i]=root[root[i]]
            i=root[i]
        return i
    for i,j in zip(*np.where(np.triu(e2==1,1)),strict=True):
        a,b=sorted((find(i),find(j)))
        root[b]=a
    groups=np.full(n,-1,dtype=np.int32)
    for i,x in enumerate(graphs):
        if x is None:continue
        family=find(i)
        if not any(e2[i,k]<0 and find(k)!=family for k in buckets[x.bucket]):
            groups[i]=family
    return groups

def build(files):
    failed=[]
    phases=Counter()
    for path in files:
        r=read(path)
        phases[r['track'],r['arm'],r['status']]+=1
        if not r['reasonable']:continue
        loc=Path(r['evidence_dir'])/r['structure_json']
        cif=loc.with_suffix('.cif')
        try:
            st=Structure.from_dict(read(loc))
            representation=Structure.from_file(cif)
            assert representation.composition.reduced_formula==st.composition.reduced_formula
            assert len(representation)==len(st)
            fingerprint=profile(st)
            assert all(np.isfinite(x).all() for x in fingerprint)
            reduced=st.get_primitive_structure()
        except Exception as e:
            failed.append(dict(sample_id=r['sample_id'],stage='geometry_or_CIF',error=repr(e)))
            continue
        try:graph,raw=directed_voltage(r['slices'])
        except Exception as e:
            graph,raw=None,[]
            failed.append(dict(sample_id=r['sample_id'],stage='graph',error=repr(e)))
        lengths=sorted(reduced.lattice.abc)
        angles=sorted(reduced.lattice.angles)
        px=dict(sample_id=r['sample_id'],part=r['track'],arm=r['arm'],task=r['task'],seed=r['train_seed'],
                group=r['request_group'],condition=r['condition'],system=r['target_system'],anchor=r['anchor'],
                n_sites=len(st),primitive_sites=len(reduced),n_nodes=len(graph.symbols) if graph is not None else None,
                native_slices=r['slices'],geometry=[np.asarray(x).tolist() for x in fingerprint],formula=st.composition.reduced_formula,
                volume_A3=st.volume,volume_atom=st.volume/len(st),lengths_A=lengths,lattice_angles_deg=angles,
                position_fractional=st.frac_coords.tolist(),position_basis='archived original PBC CIF',
                source_row=str(path),cif=identity(cif),structure_json=identity(loc),proxy=r.get('eform_proxy'),
                directed_edges=raw,graph_symbols=graph.symbols if graph is not None else None,
                normalized_multigraph=graph.edges if graph is not None else None)
        META.append(px);STRUCTS.append(st);GRAPHS.append(graph)
    return failed,{':'.join(k):v for k,v in phases.items()}

def main():
    host()
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    warnings.filterwarnings('ignore',module='pymatgen')
    files=sorted((H/'reconstruction/results').glob('*/*/*/*.json'))
    assert files and (H/'reconstruction/receipt.json').exists()
    start=time.monotonic()
    failures,hist=build(files)
    n=len(META)
    if n<2:raise ValueError('Insufficient parsed structure endpoints')
    books=defaultdict(list)
    for i,r in enumerate(META):
        books[r['formula']].append(i)
        g=GRAPHS[i]
        ng=None if g is None else Graph(g.symbols,tuple(sorted(set(g.edges))))
        NORMAL_GRAPHS.append(ng)
        if g is not None:
            CANDIDATE_BUCKETS.setdefault(g.bucket,[]).append(i)
            NORMAL_BUCKETS.setdefault(ng.bucket,[]).append(i)
    count=refs(books)
    print('geometry inputs',len(files),'parsed',n,'formula buckets',len(books),'reference',dict(count),flush=True)
    A=np.zeros((n,n),dtype=np.int8)
    E2=np.zeros_like(A)
    asymmetric=np.zeros((n,n),dtype=bool)
    for i,g in enumerate(GRAPHS):
        if g is None:E2[i,:]=E2[:,i]=-1
    normalized=E2.copy()
    exact3=[];exact2=[];norm_witnesses=[]
    # Fork shares read-only reference objects and CIFs after CPU imports. No CUDA.
    import multiprocessing as mp
    cpus=max(4,min(18,int((len(os.sched_getaffinity(0))/2-os.getloadavg()[0])*.7)))
    with ProcessPoolExecutor(max_workers=cpus,mp_context=mp.get_context('fork')) as pool:
        for ix in pool.map(e3_bucket,[z for z in books.values() if len(z)>1],chunksize=1):
            for a,b,ver,asym,err in ix:
                A[a,b]=A[b,a]=ver
                asymmetric[a,b]=asymmetric[b,a]=asym
                exact3.append(dict(id_a=META[a]['sample_id'],id_b=META[b]['sample_id'],a=a,b=b,
                                   match=ver,one_way=asym,error=err))
        print('E3 comparisons',len(exact3),flush=True)
        for ix in pool.map(e2_bucket,[(z,False) for z in CANDIDATE_BUCKETS.values() if len(z)>1],chunksize=1):
            for a,b,ver,witness,err in ix:
                E2[a,b]=E2[b,a]=ver
                exact2.append(dict(id_a=META[a]['sample_id'],id_b=META[b]['sample_id'],a=a,b=b,
                                   match=ver,witness=witness,error=err))
        norm_queue=[(z,True) for z in NORMAL_BUCKETS.values() if len(z)>1 and any(
                     GRAPHS[j]!=NORMAL_GRAPHS[j] for j in z)]
        normalized=E2.copy()
        for ix in pool.map(e2_bucket,norm_queue,chunksize=1):
            for a,b,ver,witness,err in ix:
                normalized[a,b]=normalized[b,a]=ver
                norm_witnesses.append(dict(a=a,b=b,match=ver,witness=witness,error=err))
        print('E2 comparisons',len(exact2),'normalized repeated-edge bucket pairs',len(norm_witnesses),flush=True)
        for i,z,u in pool.map(ref_one,range(n),chunksize=8):
            META[i]['matches']=z
            META[i]['ref_unknown']=u
    groups=graph_classes(E2,GRAPHS,CANDIDATE_BUCKETS)
    normalized_groups=graph_classes(normalized,NORMAL_GRAPHS,NORMAL_BUCKETS)
    for i,a in enumerate(META):
        a['i']=i
        a['E2_group']=int(groups[i]) if groups[i]>=0 else None
        a['E2_normalized_group']=int(normalized_groups[i]) if normalized_groups[i]>=0 else None
    coords=[x['geometry'] for x in META]
    d,angle=metric(coords)
    d=(d+d.T)*.5
    np.fill_diagonal(d,0.)
    d=d.astype(np.float32)
    angle=angle.astype(np.float32)
    np.savez_compressed(H/'geometry/P71_distances.npz',distance=d,angle=angle,E3=A,E3_one_way=asymmetric,E2_group=groups)
    with gzip.open(H/'periodic_graph/equivalence_witnesses.json.gz','wt') as f:
        json.dump(exact2,f,allow_nan=False)
    with gzip.open(H/'periodic_graph/normalized_equivalence_witnesses.json.gz','wt') as f:
        json.dump(norm_witnesses,f,allow_nan=False)
    with gzip.open(H/'geometry/StructureMatcher_pairs.json.gz','wt') as f:
        json.dump(exact3,f,allow_nan=False)
    write('geometry/catalogue.json',META)
    write('geometry/preparation_receipt.json',dict(input=len(files),geometry=n,failed=failures,status_hist=hist,
           references=count,unknown_e2=int((groups<0).sum()),one_way_e3=sum(x['one_way'] for x in exact3),
           unknown_e3=sum(x['match']<0 for x in exact3),comparisons_e3=len(exact3),comparisons_e2=len(exact2),
           workers=cpus,seconds=time.monotonic()-start))
    print('geometry and match complete',n,'seconds',round(time.monotonic()-start,1),flush=True)

if __name__=='__main__':main()
