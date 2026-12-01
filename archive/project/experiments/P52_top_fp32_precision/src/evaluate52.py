"""Run the pinned P50 CPU backend with the frozen request denominators."""
import json
import os
import time
from collections import Counter

from common52 import DATA, DESIGN, HERE, RUNS, digest, dump, load
from eval45 import Matcher, add_structures
from pipeline30 import choose_cpus
from supervised_pipeline46 import Pipeline
from sample52 import weight

def candidates():
    for seed in DESIGN["seeds"]:
        for arm in DESIGN["arms"]:
            for decode in ("C0","C2"):
                yield seed,arm,decode,RUNS/"generation"/str(seed)/arm/decode

def complete_gpu():
    for tag in ("sample","controls"):
        p=DATA/f"{tag}_result.json"
        if p.exists() and load(p)["status"]!="PASS":
            return True
    return (DATA/"controls_result.json").exists() or (DATA/"gpu_driver_done.json").exists()

def run():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    cpus=choose_cpus(DESIGN["cpu_core_offset"],DESIGN["cpu_workers"])
    assert len(cpus)==DESIGN["cpu_workers"]
    os.sched_setaffinity(0,set(cpus))
    start=time.monotonic()
    pool=Pipeline(HERE/"runtime/eval",len(cpus),len(cpus)*2,cpus)
    matcher=Matcher()
    pending=list(candidates())
    cells=[]
    try:
        while pending:
            ready=[x for x in pending if (x[-1]/"decode_timing.json").exists()]
            if not ready:
                if complete_gpu():
                    break
                if time.monotonic()-start>16000:
                    raise TimeoutError("P52 CPU pipeline exceeded monitor window")
                time.sleep(2)
                continue
            for seed,arm,decode,loc in ready:
                roster=load(DATA/f"requests_{seed}.json")
                raw=load(loc/"raw.json")
                _,identity,_=weight(arm,seed)
                assert [(r["candidate_id"],r["request_id"],r["rng_seed"],r["condition"],r["target_system"],r["weight_sha"])
                        for r in raw]==[(r["candidate_id"],r["request_id"],r["rng"],r["condition"],r["target_system"],identity) for r in roster]
                t=time.monotonic()
                t0=time.time()
                for row in raw:
                    pool.send(loc/"reconstruction",row)
                res=sorted(pool.drain(),key=lambda r:r["candidate_id"])
                assert len(res)==500 and [r["candidate_id"] for r in res]==list(range(500))
                dump(loc/"reconstruction.json",res)
                dump(loc/"cpu_timing.json",dict(seconds=time.monotonic()-t,unix_start=t0,cores=cpus,
                    worker_service=sum(r["worker_cpu_s"] for r in res),status_counts=dict(Counter(r["status"] for r in res))))
                add_structures(res,loc,matcher)
                dump(loc/"cpu_complete.json",dict(unix_end=time.time(),outcomes_sha=digest(loc/"outcomes.json")))
                if pool.events:
                    dump(loc/"cpu_watchdog_events.json",pool.events.copy())
                    pool.events.clear()
                cell=(seed,arm,decode)
                cells.append(cell)
                print(cell,"eligible",sum(r["eligible"] for r in res),"unique",sum(r["unique"] for r in res),flush=True)
                pending.remove((seed,arm,decode,loc))
    finally:
        pool.close()
        dump(DATA/"cpu_pipeline.json",dict(cells=cells,missing=[(s,a,d) for s,a,d,_ in pending],
             cores=cpus,wall_s=time.monotonic()-start))

if __name__=="__main__":
    run()
