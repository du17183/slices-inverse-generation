"""Stream frozen inference artifacts through the legacy CPU evaluator."""
from collections import Counter
import os
from pathlib import Path
import shutil
import time

from common62 import H,ROOT,read,sha,write
from watch62 import Workers


def initializer(scratch):
    os.environ['CUDA_VISIBLE_DEVICES']=''
    from structure_eval import init
    init(scratch)


def compute(item):
    from structure_eval import calculate
    return calculate((item['destination'],item['row']))


def cache():
    for pack,digest in [('S','19ace91e7fc1a2eaf457628db25b32935948b5fe29ea28f516e81bf531660c0b'),
                        ('L','d5471e528161b67b74391917e190aefcac87b4dc8650eb7b2af4ec56aa6bd04e')]:
        name=f'NequIP-OAM-{pack}-0.1__torchscript__cpu__torch2.9.0__nequip0.17.1.nequip.pth'
        model=Path(os.environ['SLICES_MODEL_CACHE'])/name
        if not model.exists():
            shutil.copyfile(ROOT/'runtime/cache/slices_nequip'/name,model)
        assert sha(model)==digest


def result(item,kind,packet,cpu_s,wall,pid):
    if kind=='RESULT':
        row=packet
    else:
        row=dict(item['row'],status=kind,reasonable=False,full_reconstruction=False,syntax_valid=False,
                 parse_ok=False,native_graph_ok=False,eform_proxy=None,reconstruction_error=packet,
                 evidence_dir=item['destination'])
    row.update(worker_cpu_s=cpu_s,wall_external_s=wall,worker_pid=pid)
    return row


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    from pipeline30 import choose_cpus
    from structure_eval import mkdir_output
    plan=read('configs/formal_lock.json')
    weights=read('manifests/generation_lock.json')['weights']
    n=plan['gen_count']
    pres=plan['cpu_workers']
    cores=choose_cpus(24,pres)
    assert len(cores)==pres
    cache()
    attempts=H/f'reconstruction/attempt_{time.time_ns()}'
    attempts.mkdir()
    started=time.monotonic()
    tasks=set()
    consumed=set()
    tally=Counter()
    out=H/'reconstruction/results'
    out.mkdir(exist_ok=True)
    for dec in ('C0','C2'):
        for arm in weights:
            directory=out/arm/dec
            directory.mkdir(parents=True,exist_ok=True)
            for path in directory.glob('*.json'):
                item=read(path)
                ident=f"{arm}:{dec}:{item['candidate_id']:04d}"
                assert item['sample_id']==ident and item['checkpoint_sha']==weights[arm]['sha']
                tasks.add(ident)
                tally[item['status']]+=1
    done=len(tasks)
    total=len(weights)*2*n
    pool=Workers(cores,initializer,(attempts,),compute,plan['cpu_task_timeout_s'])
    try:
        while done<total:
            if len(pool.queue)<100:
                available=sorted((H/'generation').glob('*/*/block_*.json'),
                                 key=lambda p:(p.stat().st_mtime_ns,str(p)))
                for file in available:
                    if file in consumed:
                        continue
                    block=read(file)['records']
                    unseen=[r for r in block if r['sample_id'] not in tasks]
                    consumed.add(file)
                    if not unseen:
                        continue
                    arm,dec,j=file.parts[-3:]
                    new=attempts/arm/dec/Path(j).stem
                    mkdir_output(new)
                    for row in unseen:
                        assert row['checkpoint_sha']==weights[arm]['sha']
                        task=row['sample_id']
                        assert task not in tasks
                        row.update(evidence_dir=str(new))
                        tasks.add(task)
                        pool.send(dict(row=row,destination=str(new),result_path=str(out/arm/dec/f"{row['candidate_id']:04d}.json")))
                    if len(pool.queue)>100:
                        break
            for item,kind,ret,cpu,wall,pid in pool.tick():
                row=result(item,kind,ret,cpu,wall,pid)
                assert row['sample_id']==item['row']['sample_id']
                f=Path(item['result_path'])
                assert not f.exists()
                write(f,row)
                done+=1
                tally[row['status']]+=1
                if done%100==0 or kind!='RESULT':
                    print(done,total,row['sample_id'],row['status'],round(time.monotonic()-started,2),flush=True)
                    write('metrics/reconstruction_progress.json',dict(finished=done,total=total,tally=tally))
            if (H/'STOP').exists():
                raise RuntimeError('User stop requested')
            leases=list((H/'metrics').glob('generate_gpu*_lease.tsv'))
            if len(leases)==2 and not pool.awake() and done<total and not pool.queue:
                raise RuntimeError(f'Generation ended with missing tapes, retained {done}/{total}')
    finally:
        pool.close()
    write('metrics/reconstruction_receipt.json',dict(n=done,by_status=tally,seconds=time.monotonic()-started,
         cpu_workers=pres,timeout_s=plan['cpu_task_timeout_s']))


if __name__=='__main__':
    main()
