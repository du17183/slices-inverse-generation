"""Stream paired P46 reconstructions through identical frozen CPU workers."""
from collections import Counter
import os
import time

# eval45 explicitly inserts the authenticated package path before importing slices.
from eval45 import Matcher, add_structures
from pipeline30 import choose_cpus
from supervised_pipeline46 import Pipeline
from study46 import DATA, HERE, PLAN, data, dump, runpath


def wait_for(path):
    while not path.exists():
        for phase in ("train","generate"):
            failure=DATA/f"gpu_{phase}_failure.json"
            if failure.exists():
                raise RuntimeError(f"GPU execution terminated before {path}: {data(failure)}")
        if (DATA/"gpu_generate_receipt.json").exists():
            raise RuntimeError(f"GPU process ended without {path}")
        time.sleep(.5)


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    cpus=choose_cpus(PLAN["cpu_core_offset"],PLAN["cpu_workers"])
    assert len(cpus)==PLAN["cpu_workers"]
    os.sched_setaffinity(0,set(cpus))
    order=data(DATA/"operation_order.json")
    wait_for(runpath(order[0]["seed"],order[0]["arm"])/order[0]["first"]/"decode_timing.json")
    matcher=Matcher()
    pool=Pipeline(HERE/"runtime/eval_watchdog",len(cpus),len(cpus)*2,cpus)
    start=time.monotonic()
    done=[]
    try:
        for i,item in enumerate(order):
            seed,arm,first,r=(item[k] for k in ("seed","arm","first","timing"))
            if r==1 and not (DATA/"timing_pipeline_ready.json").exists():
                dump(DATA/"timing_pipeline_ready.json",dict(groups_main=len(done),utc_s=time.time()))
            path=runpath(seed,arm,r)
            for decode in (first,"C2" if first=="C0" else "C0"):
                loc=path/decode
                if (loc/"eval_done.json").exists():
                    assert r is None
                    done.append(dict(order=i,**data(loc/"eval_done.json")))
                    continue
                wait_for(loc/"decode_timing.json")
                sample=data(loc/"raw.json")
                expected=PLAN["gen_count"] if r is None else PLAN["timing_requests"]
                assert len(sample)==expected
                cpu_beg=time.time()
                for row in sample:
                    pool.send(loc/"reconstruction",row)
                out=sorted(pool.drain(),key=lambda r:r["candidate_id"])
                dt=time.time()-cpu_beg
                assert [x["candidate_id"] for x in out]==list(range(expected))
                dump(loc/"reconstruction.json",out)
                cpu=dict(seconds=dt,workers=len(cpus),worker_service_s=sum(x["worker_cpu_s"] for x in out),
                         valid_worker_results=Counter(x["status"] for x in out),start_s=cpu_beg)
                dump(loc/"cpu_timing.json",cpu)
                add_structures(out,loc,matcher)
                finished=time.time()
                gen=data(loc/"decode_timing.json")
                unique=sum(x["unique"] for x in out)
                receipt=dict(unique=unique,requests=expected,seed=seed,arm=arm,dec=decode,round_id=r,
                     wall_start=gen["wall_start"],cpu_ready_s=cpu_beg-gen["wall_end"],wall_end=finished,
                     wall_s=finished-gen["wall_start"],clock_scope="end_to_end" if r else "overlapped_queue",
                     matching_s=data(loc/"matching.json")["matching_wall_s"])
                dump(loc/"eval_done.json",receipt)
                if pool.events:
                    dump(loc/"cpu_watchdog_events.json",pool.events)
                    pool.events.clear()
                done.append(dict(order=i,**receipt))
                print(i,seed,arm,decode,unique,expected,r,flush=True)
    finally:
        pool.close()
    dump(DATA/"cpu_receipt.json",dict(status="PASS",physical_cores=cpus,workers=len(cpus),cells=done,
                warm_s=pool.warm_seconds,excludes_gpu_wait_s=False,wall_s=time.monotonic()-start))


if __name__=="__main__":
    try:
        main()
    except BaseException as error:
        dump(DATA/"cpu_failure.json",dict(error=repr(error)))
        raise
