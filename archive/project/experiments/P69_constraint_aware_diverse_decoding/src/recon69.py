"""Replay complete frozen token tapes through the existing isolated CPU backend."""
from p69 import *
from watch62 import Workers
from reconstruct62 import initializer,compute,result
from cpu_backend63 import configure


def main():
    host()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    from pipeline30 import choose_cpus
    from structure_eval import mkdir_output
    formal=H/'manifests/formal_execution.json'
    driver=H/'metrics/gpu_driver_status.json'
    configure()
    attempt=H/f'reconstruction/attempt_{time.time_ns()}'
    attempt.mkdir()
    start=time.monotonic()
    pool=Workers(choose_cpus(24,36),initializer,(attempt,),compute,90,boot_limit=150)
    cases={}
    total=None
    done=0
    seen=set()
    pending=set()
    counts=Counter()
    def add(arm,dec,roster,n,digest):
        dest=H/f'reconstruction/results/{arm}/{dec}'
        dest.mkdir(parents=True,exist_ok=True)
        source=H/f'generation/{arm}/{dec}'
        cases[source]=(dest,read(f'manifests/{roster}')[:n],digest)
    cfg=read('manifests/input_lock.json')
    add('SMOKE','C2','smoke.json',32,cfg['weights']['Frozen']['sha'])
    try:
        while total is None or done<total:
            host()
            if total is None and formal.exists():
                p=read(formal)
                for c in p['cells']:
                    add(c['arm'],c['decoder'],c['roster'],c['n'],cfg['weights'][c['weights']]['sha'])
                total=p['total']+32
            if len(pool.queue)<130:
                files=[f for folder in cases for f in folder.glob('block_[0-9][0-9][0-9].json') if f not in seen]
                for b in sorted(files,key=lambda x:(x.stat().st_mtime_ns,str(x))):
                    dest,roster,digest=cases[b.parent]
                    out=attempt/b.parent.parent.name/b.parent.name/b.stem
                    mkdir_output(out)
                    seen.add(b)
                    for r in read(b)['records']:
                        idx=r['candidate_id']
                        keys=('request_id','target_system','condition','sampling_seed','request_group')
                        assert all(r[k]==roster[idx][k] for k in keys) and r['checkpoint_sha']==digest
                        dst=dest/f'{idx:04d}.json'
                        assert dst not in pending
                        pending.add(dst)
                        if dst.exists():
                            q=read(dst)
                            assert (q['request_id'],q['checkpoint_sha'])==(r['request_id'],r['checkpoint_sha'])
                            counts[q['status']]+=1
                            done+=1
                        else:
                            r.update(evidence_dir=str(out),decode_this=True)
                            pool.send(dict(row=r,destination=str(out),result_path=str(dst)))
                    if len(pool.queue)>=130: break
            for work,kind,ret,cpu,wall,pid in pool.tick():
                r=result(work,kind,ret,cpu,wall,pid)
                f=Path(work['result_path'])
                assert not f.exists()
                write(f,r);done+=1;counts[r['status']]+=1
                if done%100==0 or kind!='RESULT':
                    print('P69 reconstruction',done,total,r['status'],round(time.monotonic()-start,1),flush=True)
                    write('metrics/reconstruction_progress.json',dict(finished=done,total=total,by_status=counts))
            if driver.exists() and not pool.awake() and (total is None or done<total):
                raise RuntimeError(f'GPU task ended with incomplete tapes. Recorded {done}/{total}.')
    finally:
        pool.close()
        write('metrics/reconstruction_receipt.json',dict(finished=done,total=total,by_status=counts,
              wall_s=time.monotonic()-start,workers=len(pool.affinities),timeout_s=90,complete=done==total))

if __name__=='__main__':main()
