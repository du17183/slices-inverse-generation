"""Check archived inputs, copied endpoints, numerical closure and deliverable paths."""
from pathlib import Path
import re
import subprocess

from p70 import A, H, cpu, read, rows, sha


def check_identity(row):
    path=Path(row['path'])
    assert sha(path)==row['sha256'], path
    if 'bytes' in row:
        assert path.stat().st_size==row['bytes'], path


def main():
    cpu()
    for p in sorted((H/'manifests').glob('*.sha256')):
        subprocess.run(['sha256sum','--quiet','-c',str(p)],cwd=H,check=True)
    for file in ('manifests/input_manifest.json','source_audit/supporting_input_sha.json'):
        witnesses=read(file)
        for row in witnesses: check_identity(row)
        print(f'{file}: {len(witnesses)} source identities verified')
    crosscheck=read('source_audit/graph_crosscheck_identity.json')
    assert crosscheck['endpoints']==crosscheck['identical']==330
    for row in crosscheck['sources']:
        check_identity(row)
    print('330/330 P53/P54 raw voltage graph cross-checks verified')
    checkpoints={x['checkpoint']:x['sha256'] for x in rows('source_audit/runtime_checkpoint_identity.csv')}
    assert len(checkpoints)==9
    for p,s in checkpoints.items():
        assert sha(p)==s,p
    print('9 archived checkpoint binaries verified without model loading')
    data=read('geometry/catalogue_index.json')
    assert len(data)==330
    for row in data:
        key=row['sample_id'].replace(':','_')
        for record,ext in (('cif','cif'),('structure_json','json')):
            check_identity(row[record])
            copy=H/f"structures/P30/{row['arm']}/{key}.{ext}"
            assert sha(copy)==row[record]['sha256'], copy
    print('330 archived endpoints (CIF and JSON), originals and byte-identical copies verified')
    paired=rows('manifests/P30_request_pairing.csv')
    assert len(paired)==300
    for arm in ('C0','C2'):
        p=A/f'runs/{arm}/outcomes.json'
        q=H/f'manifests/P30_{arm}_original_requests.json'
        assert sha(p)==sha(q),q
    assert len(read('structures/P30_response_records.json'))==600
    assert len(rows('statistics/paired_bootstrap.csv'))==2000
    assert len(rows('statistics/sample_size_sensitivity.csv'))==8000
    assert len(rows('statistics/size_matched_point_draws.csv'))==2000
    r=read('statistics/P30_analysis.json')
    q=read('statistics/admission_decomposition.json')
    assert [r['arms'][x]['counts']['reasonable'] for x in ('C0','C2')]==[83,247]
    assert [r['arms'][x]['n'] for x in ('C0','C2')]==[83,246]
    assert [next(int(x['reasonable']) for x in read('source_audit/P16_summary.json') if x.get('arm')==arm)
            for arm in ('C0','C2')]==[101,244]
    assert r['matched_n']==83 and r['exact']['both_ge2']==0
    assert abs(r['arms']['C2']['pair']-q['recomposed'])<1e-12
    assert sum(x['pairs'] for x in q['pairs'])==246*245//2
    assert q['retained']+q['C2_only_unique']==246
    print('Request identity, P16/P30 separation, resample sizes and C2 pair-mixture closure verified')
    required=sorted(set(re.findall(r'\x60(reports/P70_[\w_]+\.(?:md|csv))\x60',(H/'manifests/user_protocol.md').read_text())))
    assert len(required)==31,len(required)
    scoped=[H/'README.md',*[H/p for p in required],H/'figures/README.md']
    for p in scoped:
        assert p.is_file() and p.stat().st_size>20,p
    bad=[]
    for p in scoped:
        for target in re.findall(r'\]\(([^)\s]+)\)',p.read_text()):
            if target.startswith(('http','#')) or target=='SHA256SUMS':
                continue
            if not (p.parent/target.split('#',1)[0]).exists():bad.append((p.name,target))
    assert not bad,bad
    assert read('figures/sample_size.alignment.json')['verdict']=='PASS'
    assert 'verdict: PASS' in (H/'figures/pdf_collisions.log').read_text()
    assert 'verdict: PASS' in (H/'figures/pdf_text.log').read_text()
    assert 'verdict: READY FOR VISUAL QA' in (H/'figures/source_preflight.log').read_text()
    print('31 required reports / summary, local links, and figure QA verified')
    print('PASS')


if __name__=='__main__':
    main()
