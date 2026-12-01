"""Run the frozen CPU reconstruction for every frozen validation pair."""
import os
from pathlib import Path
from time import monotonic,sleep
from p67 import *
from event43 import G
from watch62 import Workers
from reconstruct62 import initializer,compute,result
from cpu_backend63 import configure
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure

def main():
    cpu()
    from pipeline30 import choose_cpus
    from structure_eval import mkdir_output
    path=H/'serialization/val_tokens.json'
    until=monotonic()+1800
    while not path.is_file():
        if monotonic()>until:raise RuntimeError('No validated serialization to reconstruct')
        sleep(1)
    rows=read(path)
    assert len(rows)==238
    configure()
    zone=H/'reconstruction/validation'
    zone.mkdir()
    core=choose_cpus(24,28)
    assert len(core)==28
    pool=Workers(core,initializer,(zone,),compute,90.,boot_limit=150)
    consumed={}
    start=monotonic()
    try:
        for i,x in enumerate(rows):
            for arm in ('B0','B5'):
                dst=zone/x['group']/arm
                mkdir_output(dst)
                row=dict(candidate_id=i,request_id=f'P67-CPU-CIF-{x["group"]}',sample_id=f'{x["group"]}:{arm}',
                     slices=' '.join(G.itos[j] for j in x[arm][1:-1]),decode_this=True,evidence_dir=str(dst),
                     rng_seed=seed('cif-numerical-check',x['group'])%(2**31),dead_step=None)
                pool.send(dict(row=row,destination=str(dst),result_path=str(dst/'outcome.json')))
        while len(consumed)<2*len(rows):
            for item,k,packet,cpu_s,wall,pid in pool.tick():
                r=result(item,k,packet,cpu_s,wall,pid)
                consumed[r['sample_id']]=r
                write(item['result_path'],r)
                if len(consumed)%40==0: print('Validation CIF attempts',len(consumed),flush=True)
    finally:pool.close()
    mat=StructureMatcher(**LIMITS)
    assess=[]
    for x in rows:
        a,b=[consumed[f'{x["group"]}:{k}'] for k in ('B0','B5')]
        good=[p.get('full_reconstruction') and p.get('structure_json') is not None for p in (a,b)]
        p=[]
        for q,k in zip((a,b),good,strict=True):
            p.append((Path(q['evidence_dir'])/q['structure_json']).with_suffix('.cif') if k else None)
        comp=None
        ratio=None
        match=None
        rms=None
        err=None
        flag='BOTH_FAILED'
        try:
            if sum(good)==1:flag='ONE_FAILED'
            if all(good):
                sa,sb=[Structure.from_file(f) for f in p]
                comp=sa.composition.reduced_formula==sb.composition.reduced_formula
                ratio=(sb.volume/len(sb))/(sa.volume/len(sa))
                match=bool(mat.fit(sa,sb) and mat.fit(sb,sa))
                dist=mat.get_rms_dist(sa,sb) if match else None
                rms=list(map(float,dist)) if dist is not None else None
                flag='MATCH' if match and comp else 'DIFFERENT'
        except Exception as exc:
            flag='MATCH_ERROR'
            err=repr(exc)
        q=dict(group=x['group'],status=flag,original_status=a['status'],NRLS_status=b['status'],
               composition_equal=comp,volume_ratio_B5_B0=ratio,matcher=match,rms=rms,error=err)
        for name,path in zip(('B0','B5'),p,strict=True):
            if path is not None and path.is_file():
                q[name+'_cif']=str(path.relative_to(H));q[name+'_sha']=sha(path)
        assess.append(q)
    table('metrics/cif_validation.csv',assess)
    counts={k:sum(x['status']==k for x in assess) for k in ('MATCH','DIFFERENT','BOTH_FAILED','ONE_FAILED','MATCH_ERROR')}
    write('metrics/cif_receipt.json',dict(counts=counts,groups=len(assess),attempts=2*len(assess),cpu_workers=28,
        timeout_seconds=90,elapsed=monotonic()-start))
    print('Validation CIF',counts,flush=True)

if __name__=='__main__':main()
