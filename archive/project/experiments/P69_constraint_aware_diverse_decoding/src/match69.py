"""P66 equivalence and geometry at the immutable P69 request level."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import os
import signal
import time
import warnings

from p69 import *
from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher
from geometry38 import profile
from reference65 import raw_references
from graph65 import graph,equivalent

REF={}

def alarm(*args):
    raise TimeoutError('90 s frozen StructureMatcher task watchdog')

@lru_cache(maxsize=2048)
def parse_cif(text):
    return Structure.from_str(text,fmt='cif')

def matcher_fit(m,a,b):
    return m.fit(a,b) and m.fit(b,a)

def convert(c):
    warnings.filterwarnings('ignore',module='pymatgen')
    m=StructureMatcher(**MATCH)
    arm,dec=c['arm'],c['decoder']
    gen=H/f'generation/{arm}/{dec}'
    src=H/f'reconstruction/results/{arm}/{dec}'
    roster=read(f"manifests/{c['roster']}")[:c['n']]
    # Match against all preceding available candidates, not just first representatives,
    # so later request-group resampling can rebuild the greedy class.
    s3=defaultdict(list);s2=defaultdict(list)
    timing=[read(f)['timing'] for f in sorted(gen.glob('block_[0-9][0-9][0-9].json'))]
    expected=read('manifests/input_lock.json')['weights'][c['weights']]['sha']
    out=[]
    start=time.monotonic()
    for i,r in enumerate(roster):
        p=src/f'{i:04d}.json'
        z=read(p) if p.exists() else {}
        if z:
            assert z['checkpoint_sha']==expected and z['candidate_id']==i
            assert all(z[k]==r[k] for k in ('request_id','sampling_seed','condition','target_system'))
        reason=bool(z.get('reasonable',False))
        error=z.get('reconstruction_error')
        proxy=z.get('eform_proxy') if reason else None
        if proxy is not None and not __import__('math').isfinite(proxy):proxy=None
        f=dict(i=i,id=r['request_id'],group=r['request_group'],
               slot=r['slot'],draw=r['draw'],system=r['target_system'],target=r['condition']['formation_energy_per_atom'],
               flags={k:bool(z.get(k,False)) for k in ('reasonable','full_reconstruction','parse_ok','syntax_valid','c2_replay_pass')},
               source=str(p) if z else None,status=z.get('status','TAPE_UNAVAILABLE'),error=error,
               assoc=[],novel={},ref={},hit=proxy is not None and abs(proxy-r['condition']['formation_energy_per_atom'])<=WIDTH,
               proxy=proxy,formula=z.get('composition') if reason else None,geometry=None,
               token_count=415 if z.get('first_eos') is None else z['first_eos']+1,
               c2_issue=z.get('c2_failure'),eos=z.get('first_eos'),structure=None,graph_rep=None,graph_unknown=False,
               worker_s=z.get('wall_external_s') or 0.,cpu_s=z.get('worker_cpu_s') or 0.)
        out.append(f)
        if not reason: continue
        path=Path(z['evidence_dir'])/z['structure_json']
        f['structure']=str(path)
        f['cif_sha']=sha(path.with_suffix('.cif'))
        f['generated_log_probability']=z.get('average_log_probability')
        f['slot']=z['slot'];f['draw']=z['draw']
        st=Structure.from_dict(read(path))
        name=st.composition.reduced_formula
        assert name==f['formula']
        f['cell_contents']=tuple(sorted((k,int(v)) for k,v in st.composition.get_el_amt_dict().items()))
        f['n_sites']=len(st)
        original=signal.signal(signal.SIGALRM,alarm)
        signal.setitimer(signal.ITIMER_REAL,90.)
        try:
            for q in REF.get(name,[]):
                k=q['collection']
                if k not in f['ref'] and matcher_fit(m,st,parse_cif(q['cif'])):
                    f['ref'][k]=q['group']
                if len(f['ref'])==2:break
            f['assoc']=[k for k,a in s3[name] if matcher_fit(m,st,a)]
            f['novel']=dict(strict='supervised' not in f['ref'],old='supervised' not in f['ref'],expanded=not f['ref'])
            s3[name].append((i,st))
        except Exception as e:
            f['matcher_error']=repr(e)
        finally:
            signal.setitimer(signal.ITIMER_REAL,0)
            signal.signal(signal.SIGALRM,original)
        try:
            f['geometry']=[x.tolist() if hasattr(x,'tolist') else x for x in profile(st)]
        except Exception as e:
            f['geometry_error']=repr(e)
        try:
            g=graph(z['slices'])
            unknown=False
            for k,o in s2[g.bucket]:
                v=equivalent(g,o).verdict
                if v=='EQUAL':
                    f['graph_rep']=k
                    break
                unknown|=v=='UNKNOWN'
            if f['graph_rep'] is None:
                if unknown:f['graph_unknown']=True
                else:
                    s2[g.bucket].append((i,g))
                    f['graph_rep']=i
        except Exception as e:
            f.update(graph_error=repr(e),graph_unknown=True)
    write(f'metrics/cells/{arm}_{dec}.json',dict(cell=c,rows=out,timing=timing,seconds=time.monotonic()-start,
                 states=Counter(r['status'] for r in out),first_mtime=min((x.stat().st_mtime-y['wall_complete_s']
                 for x,y in zip(sorted(gen.glob('block_[0-9][0-9][0-9].json')),timing)),default=None),
                 last_mtime=max((x.stat().st_mtime for x in src.glob('*.json')),default=None)))
    return arm,dec,len(out),sum(bool(x['novel']) for x in out)


def main():
    # Reuse physical match relations across selectors, without recomputing chemistry.

    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    p=H/'manifests/formal_execution.json'
    while not p.exists():
        if (H/'metrics/gpu_driver_status.json').exists():raise RuntimeError('Formal execution was not sealed')
        time.sleep(2)
    plan=read(p)
    refs=raw_references()
    for a in refs.values(): REF.setdefault(a['formula'],[]).append(a)
    assert len(refs)==23583
    table('manifests/reference_library.csv',[{k:v for k,v in r.items() if k not in ('cif','tokens')}
                                           for r in refs.values()])
    scheduled=set()
    in_flight={}
    flags=H/'metrics/reconstruction_receipt.json'
    with ProcessPoolExecutor(max_workers=12) as pool:
        while len(scheduled)<len(plan['cells']) or in_flight:
            for d in plan['cells']:
                tag=(d['arm'],d['decoder'])
                if tag in scheduled:continue
                n=len(list((H/'reconstruction/results'/tag[0]/tag[1]).glob('[0-9][0-9][0-9][0-9].json')))
                complete=flags.exists()
                if n==d['n'] or complete:
                    assert n<=d['n']
                    scheduled.add(tag)
                    in_flight[tag]=pool.submit(convert,d)
            for tag,f in list(in_flight.items()):
                if f.done():
                    print('matched',f.result(),flush=True)
                    del in_flight[tag]
            time.sleep(1)
    write('metrics/matching_receipt.json',dict(cells=len(scheduled),references=len(refs)))

if __name__=='__main__':main()
