"""P62 reproducibility, equal-view isolation and checkpoint lock."""
from collections import Counter
import csv
import gzip
from itertools import combinations
import os
from pathlib import Path
import subprocess
import warnings

import numpy as np
from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher

from p63 import E,H,P62,TRAIN_SEEDS,read,write,sha,seed
from event43 import BOS,EOS
from serialize62 import certificate,digest_orbit
from data45 import START,START_SHA


def presence(rows,lookup,sample):
    classes=set()
    novel={r['id'] for r in rows if r['id']==r['representative'] and r['novel'] is True}
    for i,row in enumerate(rows):
        if sample[lookup[i]] and row['representative'] in novel:
            classes.add(row['representative'])
    return len(classes)


def bootstrap(old,groups,plan):
    keys={g:i for i,g in enumerate(groups)}
    lookup=np.asarray([keys[r['group']] for r in old['A1']])
    assert all([r['candidate'] for r in v]==list(range(500)) for v in old.values())
    assert all([r['group'] for r in v]==[r['group'] for r in old['A1']] for v in old.values())
    rng=np.random.default_rng(plan['bootstrap_seed'])
    w=rng.multinomial(len(groups),[1/len(groups)]*len(groups),size=4000)
    c={a:np.array([presence(r,lookup,b) for b in w]) for a,r in old.items()}
    q={}
    for a in ('A3','B2'):
        v=(c[a]-c['A1'])*100/500
        pt=(presence(old[a],lookup,np.ones(len(groups)))-presence(old['A1'],lookup,np.ones(len(groups))))*100/500
        raw=np.quantile(v,[.025,.975])
        q[a]=dict(point=pt,raw=raw.tolist(),centered=(raw+pt-v.mean()).tolist(),
                  bootstrap_mean=float(v.mean()))
    # Fixed-size sampling without replacement in matched four-request groups.
    fr={}
    for size in (25,50,75,100,125):
        val={a:[] for a in old}
        for _ in range(1000 if size<125 else 1):
            sel=np.zeros(125,dtype=bool)
            sel[rng.choice(125,size,replace=False)]=True
            for a,r in old.items():
                val[a].append(presence(r,lookup,sel)*100/(size*4))
        fr[size]={a:dict(mean=float(np.mean(v)),ci=np.quantile(v,[.025,.975]).tolist()) for a,v in val.items()}
        for a in ('A3','B2'):
            delta=np.asarray(val[a])-val['A1']
            fr[size][a+'_pair']=dict(mean=float(delta.mean()),ci=np.quantile(delta,[.025,.975]).tolist())
    return q,fr


def reorder(a,rows):
    matcher=StructureMatcher(ltol=.2,stol=.3,angle_tol=5)
    frozen=[]
    for i,r in enumerate(rows):
        if not r['reasonable']:
            continue
        ev=read(P62/f'reconstruction/results/{a}/C2/{i:04d}.json')
        z=Structure.from_dict(read(Path(ev['evidence_dir'])/ev['structure_json']))
        frozen.append((r,z))
    out=[]
    for order in (frozen,list(reversed(frozen))):
        bank={}
        groups=0
        nov=0
        for r,s in order:
            by=bank.setdefault(r['formula'],[])
            if not any(matcher.fit(s,z) and matcher.fit(z,s) for z in by):
                by.append(s)
                groups+=1
                nov+=r['novel'] is True
        out.append(dict(unique=groups,novel=nov))
    return out


def audit():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    warnings.filterwarnings('ignore',module='pymatgen')
    for f in ('frozen.sha256','generation.sha256'):
        subprocess.run(['sha256sum','-c','--quiet','configs/'+f],cwd=P62,check=True)
    source=read(P62/'manifests/data_lock.json')
    assert source['start_sha']==sha(START)==START_SHA
    paths={}
    owners={}
    for phase in ('train','val','test'):
        f=P62/f'equivalent_views/{phase}.json'
        assert sha(f)==source['view_hashes'][phase]
        rows=read(f)
        assert len(rows)==source['counts'][phase]
        for r in rows:
            x,y=r['A0'],r['A1']
            assert len(x)==len(y) and x[0]==y[0]==BOS and x[-1]==y[-1]==EOS
            assert len(x)<=416 and x.count(EOS)==y.count(EOS)==1
            gx=certificate(x)
            assert gx==certificate(y) and digest_orbit(gx)==r['orbit']
            assert owners.get(r['orbit'],phase)==phase
            owners[r['orbit']]=phase
            assert r['K']==2 and x!=y
        paths[phase]=dict(path=str(f),sha=sha(f),groups=len(rows))
    out=dict(initial=dict(path=str(START),sha=START_SHA),
             views=paths,p62_protocol_sha=sha(P62/'reports/P62_preregistered_analysis.md'),
             loss_sha=sha(P62/'src/loss62.py'))
    write('manifests/input_lock.json',out)
    roster=read(P62/'manifests/requests.json')
    old={a:read(P62/f'metrics/matches_{a}_C2.json') for a in ('A1','A3','B2')}
    s=read(P62/'metrics/formal_statistics.json')
    v,sub=bootstrap(old,sorted({r['crystal_group'] for r in roster}),read(P62/'configs/formal_lock.json'))
    for a,unit in v.items():
        expected=s['comparisons'][f'{a}-A1:C2']
        assert np.isclose(unit['point'],expected['delta_novel_pp']), (unit,expected)
        assert np.allclose(unit['raw'],expected['ci_novel']), (unit,expected)
    counts={a:[len(m),sum(r['reasonable'] for r in m),len({r['representative'] for r in m if r['representative'] is not None}),
               sum(r['id']==r['representative'] and r['novel'] is True for r in m)] for a,m in old.items()}
    assert counts=={'A1':[500,450,412,371],'A3':[500,478,436,392],'B2':[500,480,436,393]}
    reverse={a:reorder(a,o) for a,o in old.items()}
    write('metrics/p62_reaudit.json',dict(counts=counts,bootstrap=v,subsamples=sub,match_order=reverse))
    print('P62 counts/significance replay PASS',counts,reverse,flush=True)


if __name__=='__main__':
    audit()
