"""Recheck frozen inputs, all request tapes, reranker quotas, and deliverable hashes."""
from importlib import import_module,metadata
import inspect
import subprocess
from p69 import *


REQUIRED=('historical_mechanism_audit','related_work','algorithm_reproduction','similarity_kernel',
    'partial_graph_fingerprint','partial_graph_predictiveness','online_cadd_algorithm','online_history_protocol',
    'cpu_mechanism_audit','C2_compatibility','cpu_gate_decision','candidate_pool_protocol',
    'reranking_results','generation_protocol','generation_results','novelty_analysis','diversity_analysis',
    'same_composition_analysis','property_control','compute_efficiency','preregistered_analysis',
    'novelty_boundary','final_decision')

def verify():
    subprocess.run(['sha256sum','-c','manifests/prereg.sha256'],cwd=H,check=True)
    for name in REQUIRED: assert (H/f'reports/P69_{name}.md').stat().st_size
    assert (H/'reports/P69_experiment_summary.csv').is_file()
    inputs=read('manifests/input_lock.json')
    for p,hsh in inputs['files'].items(): assert sha(p)==hsh,p
    for roster,hsh in inputs['rosters'].items():
        assert sha(H/'manifests'/roster)==hsh,roster
    for w in inputs['weights'].values(): assert sha(w['path'])==w['sha']
    for m in read('source_audit/mechanism_inputs.json'):
        assert sha(m['path'])==m['sha'],m
    refs=rows('manifests/reference_library.csv')
    assert Counter(r['collection'] for r in refs)=={'supervised':1903,'external':21680}
    plan=read('manifests/formal_execution.json')
    r=read('metrics/reconstruction_receipt.json')
    assert r['complete'] and r['total']==plan['total']+32==r['finished']
    assert inputs['gate']['status']=='STOP' and not (H/'generation/A6').exists()
    summary={}
    unique=set()
    mstatus=Counter()
    for c in [*plan['cells'],dict(arm='SMOKE',decoder='C2',weights='Frozen',roster='smoke.json',n=32)]:
        key=f"{c['arm']}/{c['decoder']}"
        pts=sorted((H/f'generation/{key}').glob('block_[0-9][0-9][0-9].json'))
        wanted=read('manifests/'+c['roster'])
        wt=inputs['weights'][c['weights']]['sha']
        found=set()
        for block in pts:
            for a in read(block)['records']:
                i=a['candidate_id']
                assert i not in found and a['sample_id'] not in unique
                found.add(i);unique.add(a['sample_id'])
                assert all(a[k]==wanted[i][k] for k in ('request_id','slot','draw','condition','target_system','sampling_seed','request_group'))
                assert a['checkpoint_sha']==wt and len(a['token_ids'])==415
                b=read(f'reconstruction/results/{key}/{i:04}.json')
                assert (b['sample_id'],b['token_ids'],b['checkpoint_sha'])==(a['sample_id'],a['token_ids'],a['checkpoint_sha'])
                mstatus[b['status']]+=1
                if c['decoder']=='C2' and a['c2_replay_pass']:
                    assert len(a['valid_masks_hex'])==a['first_eos']+1
                    for m,tok in zip(a['valid_masks_hex'],a['token_ids']):
                        assert m is None or int(m,16)&(1<<tok)
        assert len(found)==c['n'] and found==set(range(c['n'])),key
        summary[key]=len(found)
    assert dict(mstatus)==r['by_status']
    rr=read('metrics/cells/POOL_C2.json')['rows']
    for m in ('R0','R1','R2','R3','R4'):
        z=read(f'reranking/{m}.json')
        assert len(z['selected'])==plan['slots']
        for s,j in enumerate(z['selected']):
            if j==-1: continue
            assert rr[j]['slot']==s and all(rr[j]['flags'][k] for k in
                ('reasonable','c2_replay_pass','parse_ok','full_reconstruction'))
    receipt=read('metrics/gpu_driver_status.json')
    assert receipt['status']=='PASS' and receipt['gpu_h']<=2
    assert {z['uuid'] for z in receipt['leases']}<=set(CARDS.values())
    src={}
    for m in ('partial69','dbs69','rank69','sample30','mask30','policies','generate','infer','event43',
              'kv','model27','graph65','structure_eval','reference65','geometry38','reconstruct62','watch62'):
        h=Path(inspect.getfile(import_module(m))).resolve()
        src[m]=dict(path=str(h),sha=sha(h))
    prior=read(E/'P68_conditional_transformer_vae/manifests/runtime_dependencies.json')['sources']
    frozen_shared=('sample30','mask30','policies','generate','infer','event43','kv','model27',
                   'graph65','structure_eval','reference65','geometry38','reconstruct62','watch62')
    shared={}
    for key in frozen_shared:
        if key in prior and 'sha' in prior[key]:
            shared[key]=src[key]['sha']==prior[key]['sha']
    assert all(shared.values()),shared
    ver={x:metadata.version(x) for x in ('torch','numpy','scipy','pymatgen','nequip','ase')}
    write('source_audit/runtime_dependencies.json',dict(source=src,versions=ver,stability_vs_p68=shared))
    write('manifests/verification.json',dict(required_reports=len(REQUIRED)+1,verified_request_records=len(unique),
        request_classes=summary,statuses=dict(mstatus),online_absent=True,reserved_gpu_h=receipt['gpu_h'],
        sealed_reference_count=len(refs),rosters_and_slot_constraints=True))
    print('Verified',len(unique),'unique request records and',len(REQUIRED)+1,'mandatory files',flush=True)


def hashes():
    final=H/'SHA256SUMS'
    temp=H/'SHA256SUMS.pending'
    filelist=sorted(p for p in H.rglob('*') if p.is_file() and p not in (final,temp) and
                    not any(k in p.relative_to(H).parts for k in ('.runtime','__pycache__')) and
                    not p.name.endswith('.pending'))
    with temp.open('x') as f:
        for p in filelist:f.write(sha(p)+'  '+str(p.relative_to(H))+'\n')
    temp.replace(final)
    print('Sealed',len(filelist),'artifacts',flush=True)


if __name__=='__main__':
    verify()
    hashes()
