"""FIFO C0/C2 structural evaluation with P46's supervised CPU workers."""
from collections import Counter
import os
import time

from eval45 import Matcher, add_structures
from pipeline30 import choose_cpus
from supervised_pipeline46 import Pipeline
from study47 import DATA, HERE, PLAN, data, dump, root


def wait_for(path):
    start=time.monotonic()
    while not path.exists():
        if (DATA/"gpu_failure.json").exists() or (DATA/"gpu_receipt.json").exists():
            raise RuntimeError(f"GPU run ended without {path}")
        if time.monotonic()-start>PLAN["gpu_cap_s"]:
            raise TimeoutError(f"Timed out waiting for {path}")
        time.sleep(1)


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    order=data(DATA/"operation_order.json")
    cpus=choose_cpus(PLAN["cpu_core_offset"],PLAN["cpu_workers"])
    assert len(cpus)==PLAN["cpu_workers"]
    os.sched_setaffinity(0,set(cpus))
    wait_for(root(order[0]["arm"])/order[0]["decodes"][0]/"decode_timing.json")
    start=time.monotonic()
    pool=Pipeline(HERE/"runtime/eval",len(cpus),len(cpus)*2,cpus)
    done=[]
    matcher=Matcher()
    try:
        for item in order:
            arm=item["arm"]
            for dec in item["decodes"]:
                p=root(arm)/dec
                wait_for(p/"decode_timing.json")
                raw=data(p/"raw.json")
                assert len(raw)==PLAN["gen_count"]
                t=time.monotonic()
                for row in raw:
                    pool.send(p/"reconstruction",row)
                results=sorted(pool.drain(),key=lambda r:r["candidate_id"])
                wall=time.monotonic()-t
                assert [r["candidate_id"] for r in results]==list(range(len(raw)))
                dump(p/"reconstruction.json",results)
                dump(p/"cpu_timing.json",dict(seconds=wall,worker_service=sum(r["worker_cpu_s"] for r in results),
                          status_counts=dict(Counter(r["status"] for r in results))))
                add_structures(results,p,matcher)
                if pool.events:
                    dump(p/"cpu_watchdog_events.json",pool.events.copy())
                    pool.events.clear()
                n=sum(r["unique"] for r in results)
                done.append(dict(arm=arm,decode=dec,rows=len(raw),unique=n))
                print(arm,dec,len(raw),n,flush=True)
    finally:
        pool.close()
    dump(DATA/"cpu_receipt.json",dict(status="PASS",start_policy="one warm pool",wall_s=time.monotonic()-start,
                                 cores=cpus,workers=len(cpus),cells=done,warm_s=pool.warm_seconds))


if __name__=="__main__":
    try:
        main()
    except BaseException as e:
        dump(DATA/"cpu_failure.json",dict(error=repr(e)))
        raise
