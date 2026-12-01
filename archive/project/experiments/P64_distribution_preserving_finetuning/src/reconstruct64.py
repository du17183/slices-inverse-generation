"""Stream all allowed P64 tapes through the frozen P62 CPU reconstruction workers."""
from collections import Counter
import os
from pathlib import Path
import sys
import time

from p64 import H, read, root, write
from cpu_backend63 import configure
from reconstruct62 import compute, initializer, result
from watch62 import Workers


def main(stage):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    from pipeline30 import choose_cpus
    from structure_eval import mkdir_output
    plan=read('configs/plan.json')
    manifest=read(f'manifests/{stage}_jobs.json')
    cores=choose_cpus(24,plan['cpu_workers'])
    assert len(cores)==plan['cpu_workers'],cores
    configure()
    attempts=H/f'reconstruction/attempt_{time.time_ns()}'
    attempts.mkdir()
    jobs={}
    total=0
    for sp in manifest.values():
        rows=read(sp['requests'])
        digest=sp['identity']
        for decoder in sp['decoders']:
            path=root(sp['panel'])/f"generation/{sp['label']}/{decoder}"
            out=root(sp['panel'])/f"reconstruction/results/{sp['label']}/{decoder}"
            out.mkdir(parents=True,exist_ok=True)
            jobs[path]=dict(out=out,sha=digest,requests=rows)
            total+=len(rows)
    start=time.monotonic()
    consumed=set()
    pending=set()
    tally=Counter()
    done=0
    pool=Workers(cores,initializer,(attempts,),compute,plan['cpu_task_timeout_s'])
    try:
        while done<total:
            if len(pool.queue)<140:
                files=[p for folder in jobs for p in folder.glob('block_*.json') if p not in consumed]
                for tape in sorted(files,key=lambda p:(p.stat().st_mtime_ns,str(p))):
                    j=jobs[tape.parent]
                    consumed.add(tape)
                    label='/'.join((tape.parent.parent.parent.parent.name,tape.parent.parent.name,tape.parent.name,tape.stem))
                    folder=attempts/label
                    mkdir_output(folder)
                    for row in read(tape)['records']:
                        i=row['candidate_id']
                        assert row['request_id']==j['requests'][i]['request_id'] and row['checkpoint_sha']==j['sha']
                        dst=j['out']/f'{i:04d}.json'
                        assert dst not in pending,dst
                        pending.add(dst)
                        if dst.exists():
                            prev=read(dst)
                            assert (prev['request_id'],prev['checkpoint_sha'])==(row['request_id'],row['checkpoint_sha'])
                            tally[prev['status']]+=1
                            done+=1
                        else:
                            row.update(evidence_dir=str(folder))
                            pool.send(dict(row=row,destination=str(folder),result_path=str(dst)))
                    if len(pool.queue)>140:
                        break
            for item,kind,ret,cpu,wall,pid in pool.tick():
                row=result(item,kind,ret,cpu,wall,pid)
                assert row['sample_id']==item['row']['sample_id']
                p=Path(item['result_path'])
                assert not p.exists()
                write(p,row)
                done+=1
                tally[row['status']]+=1
                if done%200==0 or kind!='RESULT':
                    print(done,total,row['sample_id'],row['status'],round(time.monotonic()-start,2),flush=True)
                    write(f'metrics/{stage}_reconstruction_progress.json',dict(finished=done,total=total,tally=tally))
            if (H/'STOP_ALL').exists():
                raise RuntimeError('Run stopped; partial reconstruction retained')
            leases=list((H/'metrics').glob(f'{stage}_gpu*_lease.tsv'))
            if len(leases)==2 and not pool.awake() and not pool.queue and done<total:
                raise RuntimeError(f'Generation ended with missing tapes, retained {done}/{total}')
    finally:
        pool.close()
    write(f'metrics/{stage}_reconstruction_receipt.json',dict(n=done,by_status=tally,seconds=time.monotonic()-start,
         cpu_workers=len(cores),timeout_s=plan['cpu_task_timeout_s']))


if __name__=='__main__':
    main(sys.argv[1])
