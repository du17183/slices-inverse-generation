"""Validation-fixture reconstruction of native-equivalent representations."""
import os
import time
from pathlib import Path
from p66 import *
from watch62 import Workers
from reconstruct62 import initializer,compute,result
from cpu_backend63 import configure
from event43 import G
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure

def main():
    host()
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    from pipeline30 import choose_cpus
    from structure_eval import mkdir_output
    configure()
    zone=H/'reconstruction/equivalence_val'
    zone.mkdir()
    v=read('serialization/val_views.json')
    v=sorted(v,key=lambda x:(len(x['A0']),x['group']))
    # Sixteen equally spaced length ranks fixed without looking at any reconstruction.
    panels=[v[(i*(len(v)-1))//15] for i in range(16)]
    blocks=[]
    lookup={}
    pool=Workers(choose_cpus(24,16),initializer,(zone,),compute,90.,boot_limit=150)
    try:
        for i,v in enumerate(panels):
            for a in ARMS:
                dst=zone/v['group']/a;mkdir_output(dst)
                row=dict(candidate_id=i,request_id=f'P66-iso-{v["group"]}',sample_id=f'{v["group"]}:{a}',
                     slices=' '.join(G.itos[j] for j in v[a][1:-1]),decode_this=True,evidence_dir=str(dst),
                     rng_seed=sid('equivalence',v['group'])%(2**31),dead_step=None)
                pool.send(dict(row=row,destination=str(dst),result_path=str(dst/'outcome.json')))
        while len(lookup)<64:
            for item,k,packet,cpu,wall,pid in pool.tick():
                r=result(item,k,packet,cpu,wall,pid)
                lookup[r['sample_id']]=r
                write(item['result_path'],r)
    finally:pool.close()
    mat=StructureMatcher(**THRESHOLD)
    for v in panels:
        plate=[lookup[f'{v["group"]}:{a}'] for a in ARMS]
        states=[r['status'] for r in plate]
        if all('structure_json' in r for r in plate):
            zz=[Structure.from_dict(read(Path(q['evidence_dir'])/q['structure_json'])) for q in plate]
            found=[bool(mat.fit(zz[0],q) and mat.fit(q,zz[0])) for q in zz]
        else:found=None
        blocks.append(dict(group=v['group'],length=len(v['A0'])-1,states=states,matches=found))
    write('metrics/native_cif_equivalence_fixtures.json',blocks)
    print('Native output fixtures',blocks,flush=True)

if __name__=='__main__':main()
