"""Check deliverable coverage, code gates and archived source identities."""
import re
from p67 import *


def main():
    cpu()
    exp=set(re.findall(r'reports/(P67_[\w.]+)',(H/'manifests/user_protocol.md').read_text()))
    files={q.name for q in (H/'reports').iterdir()}
    assert len(exp)==28 and exp==files,(exp-files,files-exp)
    report=(H/'reports/P67_final_decision.md').read_text()
    assert set(map(int,re.findall(r'^(\d+)\. ',report,re.M)))==set(range(1,26))
    for f in list((H/'reports').glob('*.md'))+[H/'README.md']:
        for loc in re.findall(r'\]\(([^)]+)\)',f.read_text()):
            if not loc.startswith('https://') and loc!='SHA256SUMS':
                p=f.parent/loc.split('#')[0]
                assert p.exists(),(f,loc)
    cp=read('metrics/cpu_certificate_receipt.json')
    assert cp['extent']==20907 and cp['successful_measurements']==3*cp['extent']
    d=read('metrics/decision.json')
    assert d['decision']=='STOP' and d['gpu_hours']==0 and d['gpu_started'] is False
    assert set(k for k,v in d['gate'].items() if not v)=={'mean_10_pct','p95','long128','CIF_paired_equivalence'}
    assert not any((H/'checkpoints').iterdir()) and not any((H/'generation').iterdir())
    bank=read('manifests/input_lock.json')
    for p,s in bank['sources'].items():assert sha(p)==s,p
    old={path.strip().removeprefix('./'):val for val,path in (line.split(maxsplit=1) for line in (P66/'SHA256SUMS').read_text().splitlines())}
    unchanged=0
    for p,expected in bank['sources'].items():
        f=Path(p)
        if f.is_relative_to(P66):
            assert expected==old[str(f.relative_to(P66))],f
            unchanged+=1
    assert unchanged>=5
    assert sha(bank['checkpoint'])==bank['checkpoint_sha']
    print('PASS',len(files),'reports, 25 answers,',cp['extent'],'view certificates,',d['cif']['attempts'],
          'CIF attempts,',unchanged,'P66 sealed inputs independently verified, zero training/generation.',flush=True)


if __name__=='__main__':main()
