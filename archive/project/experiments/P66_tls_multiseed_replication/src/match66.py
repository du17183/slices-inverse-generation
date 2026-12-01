"""Recover structural, topological and temporal evidence using frozen rules."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import math
import signal
import time
import warnings
from p66 import *
from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher
from serialize62 import read_events,dependencies,local_metrics,digest_orbit,certificate
from event43 import G,BOS
from geometry38 import profile
from reference65 import raw_references
from graph65 import graph,equivalent

REF={}
OLD_SCOPE=('strict','expanded','old')
CFIEL=('syntax_valid','parse_ok','reasonable','full_reconstruction','c2_replay_pass')

class MatchTimeout(RuntimeError): pass

def timeout(*_):raise MatchTimeout('90 s StructureMatcher watchdog')

@lru_cache(maxsize=4096)
def struct(text):
    return Structure.from_str(text,fmt='cif')

def native_mat(m,a,b):
    return m.fit(a,b) and m.fit(b,a)

def graph_summary(z):
    i=z.get('first_eos')
    if i is None or z.get('readout_status')!='OK':return None
    ids=[BOS,*z['token_ids'][:i+1]]
    try:
        ev=read_events(ids)
        edges=[e for e in ev if e[1]=='EDGE']
        links,nodes=dependencies(edges)
        decl={e[5][0]:e[2] for e in ev if e[1]=='NODE'}
        stats=local_metrics(list(range(len(edges))),edges,links,nodes,decl)
        return stats|dict(nodes=len(decl),edges=len(edges),orbit=digest_orbit(certificate(ids,ev)),
                          J_ratio=stats['J']/((len(edges)+1)/3) if stats['J'] is not None else None)
    except (ValueError,KeyError,IndexError):return None

def error_record(q,why):
    return dict(id=q['request_id'],sample_id=None,i=q['candidate_id'],group=q['crystal_group'],
                flags={k:False for k in CFIEL},status=why,assoc=[],novel={},proxy=None,hit=False,geometry=None)

def main_panel(params):
    warnings.filterwarnings('ignore',module='pymatgen')
    s,a,d,n,roster=params
    key=f'{s}_{a}_{d}'
    legacy=s=='P62'
    if legacy:
        root=P62/'reconstruction/results'/a/d
        generation=P62/'generation'/a/d
    else:
        root=H/f'reconstruction/results/{s}/{a}/{d}'
        generation=H/f'generation/{s}/{a}/{d}'
    bfiles=sorted(generation.glob('block_*.json'))
    gen={}
    timings=[]
    wt=read('manifests/formal_execution.json')['weights'][f'{s}:{a}'] if not legacy else read(P62/'manifests/generation_lock.json')['weights'][a]
    for f in bfiles:
        item=read(f)
        timings.append(item['timing'])
        for r in item['records']:
            ii=r['candidate_id']
            assert ii not in gen and r['checkpoint_sha']==wt['sha'],f
            gen[ii]=r
    base=StructureMatcher(**THRESHOLD)
    groups=defaultdict(list)
    graphs=defaultdict(list)
    match_s=0.
    data=[];t0=time.monotonic();errors=Counter();rsg={}
    graph_counts=Counter()
    statuses=Counter()
    first_wall=None
    final_wall=None
    acts=[0.,0.,0.]
    for i,r in enumerate(roster):
        assert i==r['candidate_id']
        f=root/f'{i:04d}.json'
        if not f.exists():
            data.append(error_record(r,'GENERATION_UNAVAILABLE' if i not in gen else 'RECONSTRUCTION_UNAVAILABLE'))
            statuses[data[-1]['status']]+=1
            continue
        z=read(f)
        g=gen[i]
        for k in ('request_id','crystal_group','sampling_seed','candidate_id','condition','target_system'):
            assert z[k]==g[k]==r[k],(k,f)
        for k in ('token_ids','checkpoint_sha','decoder','rng_seed','c2_failure','first_eos'):
            assert z[k]==g[k],(k,f)
        status=z['status']
        statuses[status]+=1
        rec=dict(id=r['request_id'],sample_id=z['sample_id'],i=i,group=r['crystal_group'],
                 flags={k:bool(z[k]) for k in CFIEL},status=status,assoc=[],novel={},ref={},
                 proxy=z.get('eform_proxy') if z['reasonable'] else None,hit=False,geometry=None,
                 raw_graph=graph_summary(z),eos=z['first_eos'],c2_issue=z['c2_failure'],
                 structure=None,formula=None,parse_s=z.get('stage_wall',{}).get('parse_s'),
                 reconstruction_s=z.get('stage_wall',{}).get('reconstruct_s'),
                 worker_s=z.get('wall_external_s',0) or 0,worker_cpu=z.get('worker_cpu_s',0) or 0,
                 gm_error=None,graph_rep=None,graph_unknown=False,json_path=str(f))
        data.append(rec)
        final_wall=max(f.stat().st_mtime,final_wall or 0)
        rec['token_count']=415 if z['first_eos'] is None else z['first_eos']+1
        if rec['proxy'] is not None and not math.isfinite(rec['proxy']): rec['proxy']=None
        rec['hit']=rec['proxy'] is not None and abs(rec['proxy']-r['condition']['formation_energy_per_atom'])<=WIDTH
        if not z['reasonable']: continue
        path=Path(z['evidence_dir'])/z['structure_json']
        assert path.is_file() and path.with_suffix('.cif').is_file()
        s0=Structure.from_dict(read(path))
        assert s0.composition.reduced_formula==z['composition']
        rec.update(formula=z['composition'],structure=str(path),cif_sha=sha(path.with_suffix('.cif')),
                   dmin=z.get('minimum_periodic_distance_A'),volume=z.get('volume_per_atom_A3'),
                   lattice_condition=z.get('lattice_condition'),collision=z.get('collision'))
        s0_formula=z['composition']
        begin=time.monotonic()
        own=True
        prev=signal.signal(signal.SIGALRM,timeout)
        signal.setitimer(signal.ITIMER_REAL,90.)
        try:
            options=REF.get(s0_formula,[])
            for t in options:
                k=t['collection']
                if k not in rec['ref'] and native_mat(base,s0,struct(t['cif'])):
                    rec['ref'][k]=t['group']
                if len(rec['ref'])==2:break
            rec['novel']=dict(strict='supervised' not in rec['ref'],old='supervised' not in rec['ref'],
                             expanded=not rec['ref'])
            rec['assoc']=[idx for idx,v in groups[s0_formula] if native_mat(base,s0,v)]
        except Exception as exc:
            own=False
            rec.update(novel={},assoc=[],gm_error=repr(exc))
            errors[type(exc).__name__]+=1
        finally:
            signal.setitimer(signal.ITIMER_REAL,0)
            signal.signal(signal.SIGALRM,prev)
        if own:groups[s0_formula].append((i,s0))
        match_s+=time.monotonic()-begin
        try:
            rec['geometry']=[x.tolist() if hasattr(x,'tolist') else x for x in profile(s0)]
        except Exception as exc:
            rec['geometry_error']=repr(exc);errors['fingerprint']+=1
        if rec['raw_graph'] is None:
            graph_counts['unparsed_reasonable']+=1
            continue
        try:
            gr=graph(z['slices'])
            match=None;unknown=False
            for k,v in graphs[gr.bucket]:
                verdict=equivalent(gr,v).verdict
                if verdict=='EQUAL':match=k;break
                unknown|=verdict=='UNKNOWN'
            if match is None and not unknown:
                match=i;graphs[gr.bucket].append((i,gr))
            rec.update(graph_rep=match,graph_unknown=unknown and match is None)
        except Exception as exc:
            rec.update(graph_unknown=True,graph_error=repr(exc));errors['graph']+=1
    if bfiles:
        first_wall=bfiles[0].stat().st_mtime-timings[0]['wall_complete_s']
    write(H/f'metrics/cells/{key}.json',dict(rows=data,errors=errors,status=statuses,
          n=n,graph=graph_counts,pre_match_wall=time.monotonic()-t0,match_s=match_s,timing=timings,
          stream_wall=(final_wall-first_wall) if final_wall is not None and first_wall is not None else None,
          legacy=legacy,seed=s,arm=a,dec=d))
    return key,len(gen),statuses

def main(mode):
    host();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    for a in raw_references().values():REF.setdefault(a['formula'],[]).append(a)
    jobs=[]
    if mode=='historical':
        roster=read(P62/'manifests/requests.json')
        jobs=[('P62',a,d,len(roster),roster) for a in ARMS for d in DECS]
    else:
        done=H/'metrics/reconstruction_receipt.json'
        while not done.exists():
            gate()
            if (H/'metrics/gpu_driver_status.json').exists() and read('metrics/gpu_driver_status.json')['status']!='PASS':
                raise RuntimeError('Formal pending due to GPU failure')
            time.sleep(2)
        rec=read(done);p=read('manifests/formal_execution.json')
        assert rec['finished']==rec['total']==p['total']
        for k,r in p['weights'].items():
            s,a=k.split(':')
            n=p['n'];q=read(f'manifests/requests_{s}_{n}.json')
            jobs.extend((s,a,d,n,q) for d in r['decoders'])
    with ProcessPoolExecutor(max_workers=16) as pool:
        for res in pool.map(main_panel,jobs,chunksize=1):print(res,flush=True)

if __name__=='__main__':
    import sys
    main(sys.argv[1])
