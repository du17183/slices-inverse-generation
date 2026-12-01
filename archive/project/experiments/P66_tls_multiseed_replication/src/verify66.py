"""Assert complete paired delivery without re-running or changing an analysis."""
from pathlib import Path
from collections import Counter
import re
from p66 import *

def main():
    plan=read('manifests/formal_execution.json')
    g=read('metrics/gpu_driver_status.json')
    e=read('metrics/reconstruction_receipt.json')
    st=read('metrics/statistics.json')
    assert g['status']=='PASS' and g['gpu_s']<=MAX_GPU_S
    assert e['finished']==e['total']==plan['total']
    assert len(st['formal'])==sum(len(q['decoders']) for q in plan['weights'].values())
    assert sum(q['n'] for q in st['formal'])==plan['total']
    assert sum(q['n'] for q in st['formal'] if q['arm'] in ARMS)==24*plan['n']
    assert len(list((H/'checkpoints').rglob('model.pt')))==72
    checks=Counter()
    for q in st['formal']:
        assert q['n']==plan['n'] and sum(q['statuses'].values())==plan['n']
        assert q['novel_strict']==q['novel_old']
        assert q['novel_expanded']<=q['novel_strict']<=q['unique']<=q['reasonable']<=q['full']<=q['n']
        checks['no_dropped_requests']+=q['n']
    assert len(rows('reports/P66_experiment_summary.csv'))==len(st['formal'])+8
    required=set(re.findall(r'\x60reports/(P66_[\w.]+)\x60',(H/'manifests/user_protocol.md').read_text()))
    all_files={p.name for p in (H/'reports').iterdir()}
    assert len(required)==26 and all_files==required,(all_files-required,required-all_files)
    report=(H/'reports/P66_final_decision.md').read_text()
    assert set(map(int,re.findall(r'^(\d+)\. ',report,re.M)))==set(range(1,25))
    for f in list((H/'reports').glob('*.md'))+[H/'README.md']:
        for loc in re.findall(r'\]\(([^)]+)\)',f.read_text()):
            if not loc.startswith('https://') and loc!='SHA256SUMS':
                p=f.parent/loc.split('#')[0]
                assert p.exists(),(f,loc)
    print('P66 PASS validation of',len(required),'deliverables, 24 answers, 72 snapshots and',checks['no_dropped_requests'],'formal requests')

if __name__=='__main__':main()
