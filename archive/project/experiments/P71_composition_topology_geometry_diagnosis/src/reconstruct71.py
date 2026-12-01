"""Read atomic generated blocks and reconstruct using the frozen CPU backend."""
from collections import Counter,defaultdict
import os
import time
from common71 import *

def terminal(row,status):
    return dict(row,status=status,reasonable=False,full_reconstruction=False,syntax_valid=False,
                native_graph_ok=False,parse_ok=False,eform_proxy=None,worker_cpu_s=0.,wall_external_s=0.)

def development(count):
    if count['development']!=900:return
    f=H/'reconstruction/development_coverage.json'
    if f.exists():return
    keys=defaultdict(set)
    counts=Counter()
    for p in (H/'reconstruction/results/development').glob('*/*/*.json'):
        r=read(p)
        if r['reasonable']:
            counts[r['arm']]+=1
            key=(r['task'],json.dumps(r['condition']),r['target_system'],r['composition'],r['first_eos_nodes'])
            keys[r['arm'],key].add(r['slices'])
    comp={a:{k for (arm,k),ds in keys.items() if arm==a and len(ds)>=5} for a in ARMS}
    possible=len(comp['C0']&comp['C2'])
    write(f,dict(requests=900,reasonable=dict(counts),upper_bound_common_ge5=possible,
                 note='An upper bound from exact distinct strings and lexical node count. E3 can only reduce it.'))

def main():
    start=time.monotonic()
    host()
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    from watch62 import Workers
    from reconstruct62 import initializer,compute,result
    from structure_eval import mkdir_output
    from cpu_backend63 import configure
    from pipeline30 import choose_cpus
    configure()
    load=os.getloadavg()[0]
    # Use an adaptive fixed-size pool for this run; avoid SMs and shared CPU core exhaustion.
    nworkers=max(8,min(30,int((len(os.sched_getaffinity(0))/2-load)*.70)))
    cores=choose_cpus(22,nworkers)
    attempt=H/'reconstruction'/f'attempt_{time.time_ns()}'
    attempt.mkdir()
    pool=Workers(cores,initializer,(attempt,),compute,90,boot_limit=180)
    checked=set()
    count=Counter()
    status=Counter()
    seen=set()
    out=H/'reconstruction/results'
    paths=list(out.glob('*/*/*/*.json'))
    for p in paths:
        r=read(p)
        seen.add(r['sample_id'])
        count[r['track']]+=1
        status[r['track'],r['status']]+=1
    done=len(paths)
    def save(f,row):
        nonlocal done
        if not f.exists():write(f,row)
        done+=1
        count[row['track']]+=1
        status[row['track'],row['status']]+=1
        if done%60==0:
            write('reconstruction/progress.json',dict(done=done,by_track=dict(count),wall_s=time.monotonic()-start))
            print('P71 recon',done,dict(count),round(time.monotonic()-start,1),flush=True)
    lock=read('manifests/input_lock.json')
    job_list=[r for k in ('smoke','development','natural_ceiling','anchored') for r in read(f'manifests/{k}.json')]
    jobs={r['id']:r for r in job_list}
    try:
        while True:
            stop()
            if len(pool.queue)<110:
                files=sorted((H/'generation').glob('*/*/*.json'),key=lambda v:(v.stat().st_mtime_ns,str(v)))
                for f in files:
                    if f in checked:continue
                    checked.add(f)
                    block=jobs[f.parent.name]
                    key=lock['weights'][block['run']]['checkpoint']['sha256']
                    subset=read(f)
                    assert len(subset['records'])==len(block['requests']) and subset['weight']==key
                    scratch=attempt/f.parent.parent.name/f.parent.name/f.stem
                    mkdir_output(scratch)
                    for row,q in zip(subset['records'],block['requests'],strict=True):
                        assert row['request_id']==q['request_id'] and row['arm']==f.stem
                        assert row['rng_seed']==block['rng'] and row['checkpoint_sha']==key
                        if row['sample_id'] in seen:continue
                        seen.add(row['sample_id'])
                        final=out/row['track']/row['request_group']/row['arm']/f"{row['candidate_id']:03d}.json"
                        row['evidence_dir']=str(scratch)
                        if row['prefix_status'] not in ('NOT_ANCHORED','FIXED_INPUT_MATCH'):
                            save(final,terminal(row,row['prefix_status']))
                        else:
                            pool.send(dict(row=row,destination=str(scratch),result_path=str(final)))
                    if len(pool.queue)>=130:break
            for work,kind,ret,cpu,wall,pid in pool.tick():
                z=result(work,kind,ret,cpu,wall,pid)
                save(Path(work['result_path']),z)
            development(count)
            current=set((H/'generation').glob('*/*/*.json'))
            if (H/'logs/gpu_end.json').is_file() and current<=checked and not pool.awake():
                break
            if not pool.awake():time.sleep(.75)
    finally:
        pool.close()
        write('reconstruction/receipt.json',dict(done=done,by_track=dict(count),
             status={f'{a}:{b}':n for (a,b),n in status.items()},workers=len(cores),workers_affinity=cores,
             timeout_s=90,wall_s=time.monotonic()-start,ready=True))
        print('Recon receipt',done,dict(count),flush=True)

if __name__=='__main__':main()
