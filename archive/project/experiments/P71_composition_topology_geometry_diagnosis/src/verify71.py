"""Validate final status, request accounting, paired jobs and requested files."""
from pathlib import Path
from collections import Counter
import re
import subprocess
from common71 import *


def main():
    host()
    for p in sorted((H/'manifests').glob('*.sha256')):
        subprocess.run(['sha256sum','--quiet','-c',str(p)],cwd=H,check=True)
    for p in ('manifests/historical_inputs.json','historical_audit/preserved_inputs.json'):
        z=read(p)
        for r in z:
            assert sha(Path(r['path']))==r['sha256'],r
            if 'archive' in r:
                assert sha(f"historical_audit/P70_verified_inputs/{r['archive']}")==r['sha256']
        print('Archived identities',p,len(z))
    g=read('logs/gpu_end.json')
    lock=read('manifests/formal_freeze.json')
    leases=read('logs/leases.json')
    assert g['status']=='PASS' and g['released'] and g['reserved_gpu_s']<=CAP
    assert set(g['cards'])<=CARDS.keys()
    assert abs(sum(l['s'] for l in leases)-g['reserved_gpu_s'])<1e-3
    assert all(z['rc']==0 and z['uuid']==CARDS[z['card']] for z in leases)
    print('GPU budget, model identities, and independent child exits certified')
    items=[]
    w=read('manifests/input_lock.json')
    for name in ('smoke','development','anchored','natural'):
        roster=lock['natural_roster'] if name=='natural' else read(f'manifests/{name}.json')
        for b in roster:
            model=w['weights'][b['run']]['checkpoint']['sha256']
            run_arms={}
            for a in b['arms']:
                q=read(f"generation/{b['track']}/{b['id']}/{a}.json")
                assert q['weight']==model
                assert len(q['records'])==len(b['requests'])
                assert q['timing']['physical_steps']==415
                run_arms[a]=q['timing']['physical_card']
                for r, req in zip(q['records'],b['requests'],strict=True):
                    assert r['request_id']==req['request_id'] and r['checkpoint_sha']==model
                    assert r['condition']==req['condition'] and r['target_system']==req['target_system']
                    assert r['rng_seed']==b['rng'] and len(r['token_ids'])==415
                    assert r['token_ids'][:len(b['prefix'])]==b['prefix']
                    items.append(r['sample_id'])
            assert len(set(run_arms.values()))==1
    assert len(items)==len(set(items))==5126
    assert read('reconstruction/receipt.json')['done']==len(items)
    prep=read('geometry/preparation_receipt.json')
    assert prep['input']==len(items)
    assert prep['references']=={'supervised':1903,'external':21680}
    repetitions=read('reconstruction/randomness_summary.json')['rows']
    assert len(repetitions)==8 and sum(r['completed'] for r in repetitions)==24
    assert all(r['completed']==r['planned'] and r['full']==3 for r in repetitions)
    assert read('figures/summary.alignment.json')['verdict']=='PASS'
    assert 'verdict: PASS' in (H/'figures/pdf_collisions.log').read_text()
    assert 'verdict: PASS' in (H/'figures/pdf_text.log').read_text()
    print('24 fixed-sequence reconstruction repeats, PDF text, collision and panel QA verified')
    print('All 5126 requests (generation, reconstruction or retained failure), paired cards, token prefixes and reference counts verified')
    m=read('statistics/C2_additions_against_C0.json')
    assert m['n']==747
    assert all(sum(v.values())==m['n'] for v in m['classification'].values())
    s=read('statistics/summary.json')
    assert s['repeats']==2000
    assert len(rows('statistics/natural_group_bootstrap.csv'))==2000
    assert len(rows('statistics/anchor_group_bootstrap.csv'))==2000
    valid=set(re.findall(r'\x60(reports/P71_[\w_]+\.(?:md|csv))\x60',(H/'manifests/user_protocol.md').read_text()))
    assert len(valid)==25,len(valid)
    for p in sorted([H/'README.md',*[H/x for x in valid]]):
        assert p.is_file() and p.stat().st_size>20,p
        for t in re.findall(r'\]\(([^)\s]+)\)',p.read_text()):
            if t.startswith('http') or t in ('SHA256SUMS',):continue
            assert (p.parent/t).exists(),(p,t)
    assert len(re.findall(r'^\d+\. ',(H/'reports/P71_final_decision.md').read_text(),re.M))==24
    print('25 listed report deliverables, 24 answers, and linked evidence verified')
    print('PASS')

if __name__=='__main__':main()
