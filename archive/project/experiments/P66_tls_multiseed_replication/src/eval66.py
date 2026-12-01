"""P64 CPU reconstruction, preserving all request failures and restart evidence."""
from p66 import *
from watch62 import Workers
from reconstruct62 import initializer,compute,result
from cpu_backend63 import configure


def main():
    host()
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    from pipeline30 import choose_cpus
    from structure_eval import mkdir_output
    formal=H/'manifests/formal_execution.json'
    driver=H/'metrics/gpu_driver_status.json'
    while not formal.exists():
        gate()
        if driver.exists():raise RuntimeError('No formally sealed generation after GPU driver stop')
        time.sleep(2)
    plan=read(formal)
    configure()
    cpus=choose_cpus(24,plan['cpu_workers'])
    assert len(cpus)==plan['cpu_workers']
    attempt=H/f'reconstruction/attempt_{time.time_ns()}'
    attempt.mkdir()
    t=time.monotonic()
    n=plan['n']
    cases={}
    for k,v in plan['weights'].items():
        s,a=k.split(':')
        r=read(f'manifests/requests_{s}_{n}.json')
        for d in v['decoders']:
            p=H/f'generation/{s}/{a}/{d}'
            out=H/f'reconstruction/results/{s}/{a}/{d}'
            out.mkdir(parents=True,exist_ok=True)
            cases[p]=dict(out=out,requests=r,sha=v['sha'],s=s,a=a,d=d)
    done=0; seen=set(); pending=set(); tally=Counter()
    pool=Workers(cpus,initializer,(attempt,),compute,plan['task_timeout_s'],boot_limit=150)
    try:
        while done<plan['total']:
            gate()
            if len(pool.queue)<180:
                all_blocks=[p for folder in cases for p in folder.glob('block_*.json') if p not in seen and len(p.stem)==9 and p.stem[6:].isdigit()]
                for b in sorted(all_blocks,key=lambda x:(x.stat().st_mtime_ns,str(x))):
                    c=cases[b.parent]
                    seen.add(b)
                    f=attempt/c['s']/c['a']/c['d']/b.stem
                    mkdir_output(f)
                    for r in read(b)['records']:
                        i=r['candidate_id']
                        assert c['requests'][i]['request_id']==r['request_id'] and c['sha']==r['checkpoint_sha']
                        dst=c['out']/f'{i:04d}.json'
                        assert dst not in pending
                        pending.add(dst)
                        if dst.exists():
                            x=read(dst)
                            assert (x['request_id'],x['checkpoint_sha'])==(r['request_id'],r['checkpoint_sha'])
                            tally[x['status']]+=1;done+=1
                        else:
                            r.update(evidence_dir=str(f),decode_this=True)
                            pool.send(dict(row=r,destination=str(f),result_path=str(dst)))
                    if len(pool.queue)>=180: break
            for work,kind,ret,cpu,wall,pid in pool.tick():
                r=result(work,kind,ret,cpu,wall,pid)
                p=Path(work['result_path'])
                assert not p.exists()
                write(p,r)
                done+=1;tally[r['status']]+=1
                if done%100==0 or kind!='RESULT':
                    print('P66 reconstruction',done,plan['total'],r['status'],round(time.monotonic()-t,1),flush=True)
                    write('metrics/reconstruction_progress.json',dict(finished=done,total=plan['total'],by_status=tally))
            if driver.exists() and not pool.awake() and not pool.queue and done<plan['total']:
                raise RuntimeError(f'GPU stopped before all formal tapes appeared. {done}/{plan["total"]} reconstructed')
    finally:
        pool.close()
    write('metrics/reconstruction_receipt.json',dict(finished=done,total=plan['total'],by_status=tally,wall_s=time.monotonic()-t,
            workers=len(cpus),timeout_s=plan['task_timeout_s']))
    print('P66 CPU reconstruction complete',done,tally,flush=True)

if __name__=='__main__':main()
