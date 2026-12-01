"""Restore the primary C0/C2 cohort, verify original endpoints and freeze relations."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import lru_cache
import gzip
import inspect
import math
import shutil
import signal
import warnings

import numpy as np
from pymatgen.core import Composition,Structure
from pymatgen.analysis.structure_matcher import StructureMatcher
from p70 import *
from geometry38 import profile
from graph65 import graph,Graph,equivalent,variants
from reference65 import raw_references
from event43 import G,EOS,BOS
from mask30 import Masks,Prefix

RUNS=('C0','C2')
REFS={}
LOAD=[]
SITES={}
PARSER=None


def identity(p):
    return dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size)


def parsed70(text):
    # The versioned native parser reads the voltage graph, with no geometry calculation.
    global PARSER
    if PARSER is None:
        from slices.core import SLICES
        PARSER=object.__new__(SLICES)
    PARSER.from_SLICES(text,strategy=4,fix_duplicate_edge=False)
    raw=tuple((int(i),int(j),tuple(int(k) for k in t))
              for (i,j),t in zip(PARSER.edge_indices,PARSER.to_jimages,strict=True))
    return Graph.from_edges(list(PARSER.atom_symbols),raw),raw


def expire(*_):raise TimeoutError('CPU pair evaluation deadline')


def guarded(func,*args):
    session=signal.signal(signal.SIGALRM,expire)
    signal.setitimer(signal.ITIMER_REAL,15.)
    try:
        return func(*args),None
    except Exception as exc:
        return None,f'{type(exc).__name__}: {exc}'
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        signal.signal(signal.SIGALRM,session)


def encode_condition(q):
    return json.dumps(q['condition'],sort_keys=True,separators=(',',':'))


def key(q):
    return q['task'],q['train_seed'],q['block'],q['candidate_id']


def geometry_match(s,t):
    m=StructureMatcher(**MATCH)
    f=m.fit(s,t); r=m.fit(t,s)
    return bool(f and r),bool(f!=r)


def check_protocol(full):
    aa,bb=[sorted(full[a],key=key) for a in RUNS]
    f=('condition','target_system','rng_seed','weight_sha','ar_steps','block','candidate_id','task','train_seed')
    old=read(P16/'configs/design.json')
    batches={a:{z['block']:int(z['physical_steps']) for z in rows(A/f'runs/{a}/gpu_batches.csv')} for a in RUNS}
    audit=[]
    failures=[]
    for a,b in zip(aa,bb,strict=True):
        d=[k for k in f if a[k]!=b[k]]
        if d:failures.append((a['sample_id'],b['sample_id'],d))
        audit.append(dict(block=a['block'],task=a['task'],train_seed=a['train_seed'],slot=a['candidate_id'],
            id_C0=a['sample_id'],id_C2=b['sample_id'],model_sha=a['weight_sha'],rng=a['rng_seed'],
            condition=encode_condition(a),system=a['target_system'],both_reasonable=a['reasonable'] and b['reasonable'],
            same_fields=not d,disagree=str(d)))
    assert all(z==415 for v in batches.values() for z in v.values())
    table('manifests/P30_request_pairing.csv',audit)
    aux=[]
    for a in RUNS:
        obs=[]
        for p in sorted((P16/'runs').glob(f'*/{a}/evaluation/outcomes.json')):
            obs.extend(read(p));aux.append(identity(p))
        write(f'manifests/P16_{a}_original_request_manifest.json',obs)
        assert len(obs)==300
        aux.append(dict(arm=a,requests=len(obs),reasonable=sum(x['reasonable'] for x in obs),groups=len({x['rng_seed'] for x in obs})))
    write('source_audit/P16_summary.json',aux)
    out=dict(paired=not failures,identity_mismatches=failures,pairs=len(audit),both_reasonable=sum(x['both_reasonable'] for x in audit),
        strata_counts=Counter(x['task'] for x in audit),batches=len({r['block'] for r in aa}),
        t=old['t'],k=old['k'],p=old['p'],horizon=415,tuple_fields=list(f),
        acq_counts={a:{'requests':len(x),'reasonable':sum(q['reasonable'] for q in x)} for a,x in full.items()})
    write('source_audit/protocol_identity.json',out)
    return out


def prep_refs():
    global REFS
    all_=raw_references()
    targets={Composition(q['composition']).reduced_formula for q in LOAD if q['reasonable']}
    REFS=defaultdict(list)
    archive=[]
    for r in all_.values():
        archive.append({k:v for k,v in r.items() if k not in ('cif','tokens')})
        if r['formula'] in targets:
            REFS[r['formula']].append(r)
    table('manifests/reference_library.csv',archive)
    return Counter(r['collection'] for r in all_.values())


def read_structure(z):
    p=Path(z['evidence_dir'])/z['structure_json']
    cif=p.with_suffix('.cif')
    d=Structure.from_dict(read(p))
    if not cif.is_file():raise FileNotFoundError(cif)
    # Read native CIF and verify it refers to the same geometry, then fingerprint the lossless JSON.
    c=Structure.from_file(cif)
    if c.composition.reduced_formula!=d.composition.reduced_formula:
        raise ValueError('CIF/JSON composition mismatch')
    f=H/f"structures/P30/{z['arm']}"
    f.mkdir(parents=True,exist_ok=True)
    k=z['sample_id'].replace(':','_')
    for source in (p,cif):
        shutil.copyfile(source,f/(k+source.suffix))
    return d,identity(cif),identity(p)


@lru_cache(maxsize=256)
def ref_st(txt):
    return Structure.from_str(txt,fmt='cif')


def references(s,g):
    matches={'supervised':None,'external':None}
    top={'supervised':None,'external':None}
    unresolved={'e3':0,'e2':0}
    for ref in REFS[s.composition.reduced_formula]:
        q=ref['collection']
        if matches[q] is None:
            score,err=guarded(geometry_match,s,ref_st(ref['cif']))
            if err:unresolved['e3']+=1
            elif score[0]:matches[q]=ref['group']
        if g is not None and top[q] is None:
            try:b=graph(ref['tokens'])
            except (AssertionError,ValueError,IndexError,KeyError):
                unresolved['e2']+=1
            else:
                if b.bucket==g.bucket:
                    res,err=guarded(equivalent,g,b)
                    if err or res.verdict=='UNKNOWN':unresolved['e2']+=1
                    elif res.verdict=='EQUAL':top[q]=ref['group']
    return matches,top,unresolved


def analyze_structure(i):
    warnings.filterwarnings('ignore',module='pymatgen')
    z=LOAD[i]
    out=dict(i=i,sample_id=z['sample_id'],arm=z['arm'],task=z['task'],train_seed=z['train_seed'],
        group=z['block'],condition=encode_condition(z),system=z['target_system'],slot=z['candidate_id'],
        rng_seed=z['rng_seed'],status=z['status'],flags={k:bool(z[k]) for k in PHYS},
        first_eos=z['first_eos'],error=z.get('error'),first_eos_covered=z.get('first_eos_covered'),
        first_eos_nodes=z.get('first_eos_nodes'),eos_rejection=len(z['eos_rejected_steps']),
        changed_top=z['changed_top_choice'])
    if not z['reasonable']:
        return out
    st,err=guarded(read_structure,z)
    if err:
        out['unavailable_endpoint']=err
        return out
    s,c,j=st
    f,err=guarded(profile,s)
    if err:
        out['fingerprint_error']=err
        return out
    out.update(cif=c,structure_json=j,formula=s.composition.reduced_formula,
               elements=s.composition.get_el_amt_dict(),element_ratios=s.composition.fractional_composition.get_el_amt_dict(),
               n_atoms=len(s),volume_A3=s.volume,geometry=[x.tolist() if hasattr(x,'tolist') else x for x in f],
               matcher_input='lossless archived JSON')
    gg,err=guarded(parsed70,z['slices'])
    g=None
    if err:
        out['graph_error']=err
    else:
        g,raw=gg
        out['voltage']=dict(symbols=g.symbols,normalized_edges=g.edges,raw_edges=raw,
                            normalized_duplicates=len(raw)-len(g.edges),
                            self_loops=sum(a==b for a,b,t in raw),bucket=g.bucket)
    out['matches'],out['graph_matches'],out['reference_unresolved']=references(s,g)
    return out


def scan_masks(t):
    """Recover legal set size along observed first-EOS trace. No probabilities are imputed."""
    state=Prefix(G)
    ms=Masks(G)
    eligible_chars=[]
    first=None
    n=415 if t['first_eos'] is None else t['first_eos']+1
    for j,i in enumerate(t['token_ids'][:n]):
        word=G.itos[i]
        phase=state.phase
        remaining=415-j
        allowed=ms.allowed_ids(state,remaining)
        u=max(0,state.n-state.coverage_bits.bit_count())
        after_slots=remaining-(3*((u+1)//2))
        invalid=allowed is None or i not in allowed
        role=phase
        if word=='<':role='EOS'
        elif phase in ('atoms','edge') and word in G.indices:role='U'
        elif phase=='second':role='V'
        elif phase=='image':role='periodic'
        step=dict(step=j,phase=phase,role=role,legal_count=None if allowed is None else len(allowed),
             missing_nodes=u,remaining=remaining,budget_index=after_slots,
             n_nodes=state.n,raw_selected_id=i,legal=not invalid)
        eligible_chars.append(step)
        if first is None and invalid:
            if word=='<' and u:why='EOS_NODE_COVERAGE'
            elif word=='<':why='EOS_OR_INCOMPLETE_EVENT'
            elif phase=='second' and (word not in G.indices or G.indices[word]>=state.n):why='V_ENDPOINT'
            elif phase in ('atoms','edge') and word in G.indices and G.indices[word]>=state.n:why='U_ENDPOINT'
            elif phase=='image' and word not in G.labels:why='PERIODIC_LABEL'
            elif phase=='atoms' and word in G.elements and state.n>=len(G.indices):why='NODE_CAP'
            elif phase=='header':why='HEADER_OR_REMAINING_BUDGET'
            elif allowed is not None and after_slots<=4:why='CLOSURE_BUDGET_OR_GRAMMAR'
            else:why='OTHER_NATIVE_MASK_DENIAL'
            first=step|{'reason':why}
        state.append(word)
        if word=='<' or state.phase=='unknown':break
    return dict(sample_id=t['sample_id'],arm=t['arm'],group=t['block'],task=t['task'],train_seed=t['train_seed'],
                first_violation=first,trace=eligible_chars,replay=(first is None and t['first_eos'] is not None),
                no_eos=t['first_eos'] is None,stopped_phase=state.phase)


def cpu_workers():
    try:load=float(Path('/proc/loadavg').read_text().split()[0])
    except (OSError,ValueError):load=len(os.sched_getaffinity(0))/2
    return min(8,max(1,int((len(os.sched_getaffinity(0))-load)/8)))


def manifest_paths(rr):
    source=[P16/'configs/design.json',P30/'config/design.json',P30/'data/A_statistics.json',
            P30/'data/A_diversity_size_matched.json',P10,P69/'manifests/reference_library.csv',
            P69/'metrics/statistics.json',P69/'metrics/mechanism_gate.json',P68/'metrics/statistics.json',
            P68/'latent_analysis/validation_summary.json',P66/'manifests/formal_execution.json']
    source.extend(A/f'runs/{a}/{f}' for a in ('C0','C1','N1','N2','C2','C3') for f in ('outcomes.json','gpu_batches.csv'))
    source.extend(sorted((P69/'reranking').glob('R?.json')))
    source.extend((P69/'metrics/cells'/f'{q}.json') for q in ('POOL_C2','A0_C0','A0_C2','A1_C0'))
    for p in ('sample30','mask30','policies','mbr28','geometry38','graph65','reference65','structure_eval'):
        from importlib.util import find_spec
        source.append(Path(find_spec(p).origin).resolve())
    write('manifests/input_manifest.json',[identity(p) for p in source])


def main():
    cpu();started=time.monotonic()
    global LOAD
    full={a:read(A/f'runs/{a}/outcomes.json') for a in RUNS}
    check_protocol(full)
    for a,x in full.items():shutil.copyfile(A/f'runs/{a}/outcomes.json',H/f'manifests/P30_{a}_original_requests.json')
    LOAD=sum([sorted(full[a],key=key) for a in RUNS],[])
    manifest_paths(LOAD)
    ref=prep_refs()
    print('P70 matched protocol, references',ref,'workers',cpu_workers(),flush=True)
    with ProcessPoolExecutor(max_workers=cpu_workers()) as pool:
        rows_=list(pool.map(analyze_structure,range(len(LOAD)),chunksize=4))
    tests=[]
    for r in rows_:
        q=r.get('voltage')
        if q and all(t['arm']!=r['arm'] for t in tests):
            g=Graph(tuple(q['symbols']),tuple((a,b,tuple(v)) for a,b,v in q['normalized_edges']))
            tests.append(dict(arm=r['arm'],sample_id=r['sample_id'],
                              checks={n:equivalent(g,h).verdict for n,h in variants(g)}))
    write('periodic_graph/invariance.json',tests)
    per={}
    with gzip.open(H/'source_audit/P30_prefix_mask_replay.jsonl.gz','wt') as fh:
        for t,z in zip(LOAD,rows_,strict=True):
            m=scan_masks(t)
            z['c2_replay']=m['replay']
            z['first_violation']=m['first_violation']
            v=[q['legal_count'] for q in m['trace'] if q['legal_count'] is not None]
            z['mean_valid_count']=float(np.mean(v)) if v else None
            z['prefix_stage_counts']=dict(Counter(q['role'] for q in m['trace']))
            fh.write(json.dumps(m)+'\n')
    write('structures/P30_response_records.json',rows_)
    write('logs/ingest_receipt.json',dict(wall_s=time.monotonic()-started,workers=cpu_workers(),
             requests=len(rows_),geometry=sum('geometry' in p for p in rows_),reference_counts=ref,
             errors=dict(Counter(x for r in rows_ for x in ('unavailable_endpoint','fingerprint_error','graph_error') if x in r))))
    print('P70 endpoint inventory complete',len(rows_),time.monotonic()-started,flush=True)

if __name__=='__main__':main()
