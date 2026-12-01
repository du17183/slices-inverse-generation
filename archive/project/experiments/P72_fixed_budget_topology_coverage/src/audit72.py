"""Restore natural request and graph/structure identities without rerunning generation."""
from collections import Counter,defaultdict
import gzip
import json
import shutil
import subprocess
import time

import numpy as np
from common72 import *


def ordered_unique(ids,E3):
    seen=[]
    for i in sorted(set(ids)):
        if not np.any(E3[i,seen]!=0):seen.append(i)
    return seen


def stream(p,x):
    with gzip.open(H/p,'wt',encoding='utf-8') as f:
        for row in x:f.write(json.dumps(row,allow_nan=False,ensure_ascii=False)+'\n')


def replay(ids,g,masks,Prefix):
    s=Prefix(g)
    for i,k in enumerate(ids):
        if k not in masks.allowed_ids(s,415-i):
            return dict(pass_eos=False,first_blocked=i,word=g.itos[k],phase=s.phase)
        if k==g.stoi['<']:return dict(pass_eos=True,first_blocked=None,word=None,phase=s.phase)
        s.append(g.itos[k])
    return dict(pass_eos=False,first_blocked=None,word=None,phase=s.phase)


def main():
    cpu()
    t=time.monotonic()
    subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=P71,check=True)
    subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=P70,check=True)
    source=[P71/'SHA256SUMS',P70/'SHA256SUMS',P71/'geometry/catalogue.json',
            P71/'geometry/P71_distances.npz',P71/'geometry/StructureMatcher_pairs.json.gz',
            P71/'periodic_graph/equivalence_witnesses.json.gz',P71/'periodic_graph/normalized_equivalence_witnesses.json.gz',
            P71/'logs/leases.json',P71/'logs/gpu_end.json',P71/'logs/gpu_inference_accounting.csv',
            P71/'reconstruction/receipt.json',P71/'statistics/C2_additions_against_C0.json',
            P71/'periodic_graph/C2_addition_classification.csv',P71/'statistics/summary.json',
            P71/'statistics/anchored_equal_counts.csv',P71/'reconstruction/randomness_summary.json',
            P71/'periodic_graph/same_E2_geometry.json',P71/'statistics/natural_admission.json',
            P71/'manifests/input_lock.json',P71/'manifests/formal_freeze.json',
            P71/'src/stats71.py',P71/'src/common71.py',P71/'src/geometry71.py',
            P71/'src/admission71.py',P71/'src/membership71.py',P71/'src/generate71.py',
            P69/'metrics/cells/POOL_C2.json',P69/'metrics/statistics.json',
            *[P69/f'reranking/R{i}.json' for i in range(5)],
            P65/'src/reference65.py',P65/'src/graph65.py',
            P65/'reference_library/exposure_summary.json',P70/'manifests/reference_library.csv',P10]
    write('manifests/source_files.json',[identity(p) for p in source])
    plan=read(P71/'manifests/formal_freeze.json')
    shutil.copyfile(P71/'manifests/formal_freeze.json',H/'historical_audit/P71_formal_freeze.json')
    lock=read(P71/'manifests/input_lock.json')
    from constraints import Grammar
    from mask30 import Prefix,Masks
    g=Grammar(read(Path(next(iter(lock['weights'].values()))['vocab']['path']))['stoi'])
    masks=Masks(g)
    paths={}
    for f in sorted((P71/'reconstruction/results/natural').glob('*/*/*.json')):
        v=read(f)
        assert v['sample_id'] not in paths
        paths[v['sample_id']]=(f,v)
    generation=[]
    bridge=[]
    outcomes=[]
    block_times=[]
    cifs=[]
    catalog=read(P71/'geometry/catalogue.json')
    z=[r for r in catalog if r['part']=='natural']
    lookup={a['sample_id']:a for a in z}
    assert len(lookup)==1747
    status=Counter()
    for b in plan['natural_roster']:
        root=P71/f"generation/natural/{b['id']}"
        sha_weight=lock['weights'][b['run']]['checkpoint']['sha256']
        devices=set()
        for a in ARMS:
            f=root/f'{a}.json'
            obj=read(f)
            timing=obj['timing']
            devices.add(timing['physical_card'])
            assert timing['physical_steps']==415 and len(obj['records'])==len(b['requests']) and sha_weight==obj['weight']
            block_times.append(dict(group=b['id'],arm=a,file=str(f),commit_ns=f.stat().st_mtime_ns,**timing))
            for req,r in zip(b['requests'],obj['records'],strict=True):
                raw_path,s=paths.pop(r['sample_id'])
                assert all(r[k]==s[k] for k in r), (r['sample_id'],'continuity')
                assert all(req[k]==r[k] for k in req) and r['rng_seed']==b['rng'] and r['checkpoint_sha']==sha_weight
                assert len(r['token_ids'])==415
                status[a,s['status']]+=1
                rec=replay(r['token_ids'],g,masks,Prefix)
                j=lookup.get(r['sample_id'])
                assert bool(j)==s['reasonable']
                idx=dict(sample_id=r['sample_id'],request_id=r['request_id'],arm=a,group=b['id'],
                         seed=r['train_seed'],rng_seed=r['rng_seed'],condition=r['condition'],system=r['target_system'],
                         task=r['task'],weight=sha_weight,reasonable=s['reasonable'],full=s['full_reconstruction'],
                         parsed=s['parse_ok'],native=s['native_graph_ok'],parser_status=s['status'],
                         filepath=str(raw_path),matched_endpoint=j['i'] if j else None,**rec)
                if s['full_reconstruction']:
                    endpoint=Path(s['evidence_dir'])/s['structure_json']
                    cif=endpoint.with_suffix('.cif')
                    orig=identity(cif)
                    if j:assert orig==j['cif'],(r['sample_id'],orig,j['cif'])
                    cifs.append(dict(request_id=r['request_id'],sample_id=r['sample_id'],arm=a,
                                     reasonable=s['reasonable'],**orig))
                bridge.append(idx)
                generation.append(dict(source=str(f),**r))
                outcomes.append(dict(source=str(raw_path),**s))
        assert len(devices)==1,b['id']
    assert not paths and len(bridge)==3000 and len(cifs)==1752
    stream('historical_audit/P71_natural_generation.jsonl.gz',generation)
    stream('historical_audit/P71_natural_outcomes.jsonl.gz',outcomes)
    table('structure_identity/request_lineage.csv',bridge)
    table('structure_identity/CIF_index.csv',cifs)
    write('compute_budget/natural_batches.json',block_times)
    with np.load(P71/'geometry/P71_distances.npz',allow_pickle=False) as ar:
        positions=[q['i'] for q in z]
        current=np.ix_(positions,positions)
        M=ar['E3'][current]
        D=ar['distance'][current]
        A=ar['angle'][current]
        O=ar['E3_one_way'][current]
    inventory={}
    aliases=[]
    for a in ARMS:
        original=[i for i,r in enumerate(z) if r['arm']==a]
        u=ordered_unique(original,M)
        inventory[a]=dict(reasonable=original,unique=u)
        for i in original:
            if i not in u:
                match=[j for j in u if M[i,j]==1]
                aliases.append(dict(arm=a,index=i,sample_id=z[i]['sample_id'],canonical=match[0] if match else None,
                               canonical_request=z[match[0]]['sample_id'] if match else None,
                               across_groups=bool(match and z[match[0]]['group']!=z[i]['group'])))
    assert [(len(v['reasonable']),len(v['unique'])) for v in inventory.values()]==[(500,492),(1247,1237)]
    assert len({r['request_id'] for r in bridge})==1500
    assert len({r['sample_id'] for r in bridge})==3000
    table('structure_identity/E3_request_aliases.csv',aliases)
    write('structure_identity/natural_catalogue.json',z)
    write('structure_identity/arms.json',inventory)
    np.savez_compressed(H/'geometry/natural_distances.npz',distance=D,angle=A,E3=M,one_way=O)
    cert={}
    for p,d in [('periodic_graph/equivalence_witnesses.json.gz','periodic_graph/P71_natural_E2_certificates.json.gz'),
                ('geometry/StructureMatcher_pairs.json.gz','structure_identity/P71_natural_E3_certificates.json.gz')]:
        with gzip.open(P71/p,'rt') as f:data=json.load(f)
        natural=[r for r in data if r['id_a'] in lookup and r['id_b'] in lookup]
        with gzip.open(H/d,'wt') as f:json.dump(natural,f,separators=(',',':'))
        cert[d]=len(natural)
    accepted={}
    for a in ARMS:
        rr=[r for r in bridge if r['arm']==a]
        accepted[a]=dict(requests=len(rr),strict_replay=sum(q['pass_eos'] for q in rr),
                         blocked=Counter(q['word'] or 'NO_BLOCK' for q in rr if not q['pass_eos']),
                         aliases=sum(x['arm']==a for x in aliases),
                         aliases_across_group=sum(x['arm']==a and x['across_groups'] for x in aliases))
    membership=read(P71/'statistics/C2_additions_against_C0.json')
    hist_rows=rows(P71/'periodic_graph/C2_addition_classification.csv')
    derived={k:dict(Counter(z['classification'] for z in hist_rows if z['scope']==k))
             for k in ('all_observed_C0','same_task_condition_system_nodes')}
    assert all(sum(v.values())==747 for v in derived.values()) and derived==membership['classification']
    write('historical_audit/receipt.json',dict(load_s=time.monotonic()-t,accepted=accepted,
          requests=3000,CIF=1752,n_E3_unknown_pairs=int((M==-1).sum()//2),
          n_E3_one_way=int(O.sum()//2),certificates=cert,status={f'{a}:{s}':v for (a,s),v in status.items()},
          archived_addition_sources=derived))
    print('P71/P70 SHA verified; restored 3000 tapes, 1752 CIF, 1747 reasonable and 1729 E3 representatives.',flush=True)

if __name__=='__main__':main()
