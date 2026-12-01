"""Verify completed formal exposure and raw/structure relations before sealing."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common62 import H,E,ROOT,ARMS,read,write,sha


def main():
    plan=read('configs/formal_lock.json')
    lock=read('manifests/generation_lock.json')
    roster=read('manifests/requests.json')
    stats=read('metrics/formal_statistics.json')
    assert lock['roster_sha']==sha(H/'manifests/requests.json')
    for name,d in plan['hashes'].items():
        assert sha(H/name)==d
    assert len({x['request_id'] for x in roster})==len(roster)==500
    ck={}
    files_to_verify={v['path']:v['sha'] for v in lock['weights'].values()}
    n=0
    timeouts=0
    for arm,v in lock['weights'].items():
        if arm in ARMS:
            r=read(f'metrics/train_{arm}.json')
            assert r['updates']==plan['updates']
            for row in r['completed'].values():
                path=H/f"checkpoints/{arm}/{row['label']}/model.pt"
                files_to_verify[str(path)]=row['model_sha']
                ck[str(path.relative_to(H))]=row['model_sha']
        for dec in ('C0','C2'):
            name=f'{arm}:{dec}'
            test=[]
            for packet in sorted((H/f'generation/{arm}/{dec}').glob('block_*.json')):
                block=read(packet)
                assert block['timing']['physical_steps']==415
                for row in block['records']:
                    i=row['candidate_id']
                    assert i==len(test) and len(row['token_ids'])==415
                    assert row['sample_id']==f'{name}:{i:04d}'
                    assert row['checkpoint_sha']==v['sha']
                    assert row['request_id']==roster[i]['request_id'] and row['sampling_seed']==roster[i]['sampling_seed']
                    r=read(f'reconstruction/results/{arm}/{dec}/{i:04d}.json')
                    assert r['token_ids']==row['token_ids'] and r['sample_id']==row['sample_id']
                    assert r['checkpoint_sha']==v['sha']
                    if r['full_reconstruction']:
                        s=Path(r['evidence_dir'])/r['structure_json']
                        assert s.is_file() and s.with_suffix('.cif').is_file()
                    n+=1
                    timeouts+=r['status']=='WATCHDOG_TIMEOUT'
                    test.append(r['status'])
            assert len(test)==len(roster)==stats['arms'][name]['n']
            assert dict(Counter(test))==stats['arms'][name]['flow_status']
        print('row identities',arm,'PASS',flush=True)
    status=read('metrics/reconstruction_receipt.json')
    assert n==status['n']==9000
    assert timeouts==status['by_status'].get('WATCHDOG_TIMEOUT',0)
    assert len(ck)>=30
    with ThreadPoolExecutor(max_workers=10) as pool:
        for (path,d),actual in zip(files_to_verify.items(),pool.map(sha,files_to_verify),strict=True):
            assert d==actual,path
    print('checkpoint SHA PASS',len(files_to_verify),flush=True)
    files=list(Path(x['path']) for x in lock['weights'].values() if not Path(x['path']).is_relative_to(H))
    names=[('P30_constrained_curriculum/src',x) for x in ('sample30.py','mask30.py','pipeline30.py')]
    names += [('P43_structured_sequence_research/scripts','event43.py'),
              ('P28_fudge_mbr/src','readout28.py'),('P17_cross_attention/src','structure_eval.py'),
              ('P29_serialization_cfg/data','view_lock.json'),('P26_dataset_reconstruction/reports','P26_dataset_A_manifest.csv'),
              ('P27_pretrain_transfer/data_manifest','data_lock.json')]
    files += [E/dir_/f for dir_,f in names]
    files += [ROOT/x for x in ('scripts/evaluate.py','configs/development.json',
              'repositories/SLICES-v4.0.2/MatterGPT/2_decode/workflow/chemPotMP.json')]
    files.append(Path(read('manifests/data_lock.json')['checkpoint']))
    files += list((H/'.runtime/models').glob('*.pth'))
    files += sorted((H/'.runtime').glob('Cython-*.whl'))
    (H/'manifests/external_inputs.sha256').write_text(''.join(f'{sha(x)}  {x}\n' for x in files))
    write('metrics/evidence_check.json',dict(status='PASS',matched_requests=n,
                    native_watchdog_timeouts=timeouts,published_checkpoints=len(ck),
                    declared_budget=plan['maximum_gpu_s'],validated_sha=ck))
    print('PASS',n,len(ck),timeouts,flush=True)


if __name__=='__main__':
    main()
