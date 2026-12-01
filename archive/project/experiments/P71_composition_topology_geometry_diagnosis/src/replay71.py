"""Small, isolated CPU reconstruction repeat of identical saved token sequences."""
from collections import Counter,defaultdict
from itertools import combinations
import math
import os
from pathlib import Path
import time

import numpy as np
from pymatgen.core import Structure
from common71 import *

def make_plan():
    z=read('geometry/catalogue.json')
    chosen=[]
    for part in ('natural','anchored'):
        banks=defaultdict(list)
        for r in z:
            if r['part']==part and r['E2_group'] is not None:
                banks[(r['formula'],r['n_nodes'],r['E2_group'])].append(r)
        keys=sorted(banks,key=lambda k:(-int(len(banks[k])>=2),str(k)))
        for k in keys[:4]:
            first=min(banks[k],key=lambda r:hashlib.sha256(r['sample_id'].encode()).hexdigest())
            chosen.append(dict(case=f'RR{len(chosen)+1:02d}',track=part,source=first['source_row'],
                               sample_id=first['sample_id'],formula=first['formula'],n_nodes=first['n_nodes'],
                               graph=k[2],n_historical=len(banks[k]),original_slices=first['native_slices']))
    plan=[]
    for i,r in enumerate(chosen):
        plan.append(dict(**r,seeds=[3171400000+64*i+j for j in (3,7,11)]))
    return plan

def main():
    host()
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    from watch62 import Workers
    from reconstruct62 import initializer,compute,result
    from structure_eval import mkdir_output
    from cpu_backend63 import configure
    from pipeline30 import choose_cpus
    configure()
    plan=make_plan()
    if not plan:
        write('reconstruction/randomness_summary.json',dict(note='No certified E2 data',rows=[]))
        return
    lock='manifests/reconstruction_repeats.json'
    if (H/lock).exists():
        assert read(lock)==plan and (H/'manifests/reconstruction_repeats.sha256').read_text().split()[0]==sha(lock)
    else:
        write(lock,plan)
        (H/'manifests/reconstruction_repeats.sha256').write_text(sha(lock)+'  '+lock+'\n')
    out=H/'reconstruction'/f'randomness_{time.time_ns()}'
    out.mkdir()
    workers=Workers(choose_cpus(31,8),initializer,(out,),compute,90,boot_limit=180)
    records=defaultdict(list)
    t=time.monotonic()
    try:
        for x in plan:
            endpoint=read(Path(x['source']))
            block=read(f"generation/{endpoint['track']}/{endpoint['request_group']}/{endpoint['arm']}.json")
            r=next(q for q in block['records'] if q['sample_id']==x['sample_id'])
            assert r['slices']==x['original_slices'] and r['token_ids']==endpoint['token_ids']
            for seed in x['seeds']:
                dest=out/x['case']/str(seed)
                mkdir_output(dest)
                # The original evaluator uses rng_seed + candidate_id.
                q=dict(r,rng_seed=seed,candidate_id=0,replicate=seed,repeat_case=x['case'],evidence_dir=str(dest))
                workers.send(dict(row=q,destination=str(dest),result_path=str(dest/'outcome.json')))
        while workers.awake():
            stop()
            for item,kind,packet,cpu,wall,pid in workers.tick():
                row=result(item,kind,packet,cpu,wall,pid)
                write(Path(item['result_path']),row)
                records[row['repeat_case']].append(row)
    finally:
        workers.close()
    from geometry38 import profile,metric
    from geometry71 import frozen_pair,guarded
    metrics=[]
    for x in plan:
        rr=sorted(records[x['case']],key=lambda r:r['replicate'])
        used=[]
        profiles=[]
        for r in rr:
            if r['reasonable']:
                path=Path(r['evidence_dir'])/r['structure_json']
                s=Structure.from_dict(read(path))
                profiles.append(profile(s))
                used.append(s)
        witnesses=[]
        dedup=[]
        for i,s in enumerate(used):
            known=[]
            for j,a in enumerate(used[:i]):
                z,e=guarded(frozen_pair,s,a)
                witnesses.append(dict(i=i,j=j,verdict=None if e else z[0],one_way=None if e else z[1],error=e))
                known.append(None if e else z[0])
            if not known or not any(v!=0 for v in known):dedup.append(i)
        d=None
        if len(profiles)>=2:
            m,_=metric(profiles)
            d=float(np.mean(m[np.triu_indices(len(profiles),1)]))
        metrics.append(dict(case=x['case'],part=x['track'],formula=x['formula'],n_nodes=x['n_nodes'],E2=x['graph'],
              planned=len(x['seeds']),completed=len(rr),full=sum(r['full_reconstruction'] for r in rr),
              reasonable=len(used),n_E3=len(dedup),mean_geometry=d,status=Counter(r['status'] for r in rr),witnesses=witnesses,
              cpu_s=sum(r.get('worker_cpu_s') or 0 for r in rr)))
    write('reconstruction/randomness_summary.json',dict(wall_s=time.monotonic()-t,rows=metrics,
          source='Identical SLICES with different P17 CPU-evaluator RNG seeds; frozen built-in embedding; no user-defined initial-coordinate perturbation.'))
    print('CPU repeats complete',len(metrics),round(time.monotonic()-t,1),flush=True)

if __name__=='__main__':main()
