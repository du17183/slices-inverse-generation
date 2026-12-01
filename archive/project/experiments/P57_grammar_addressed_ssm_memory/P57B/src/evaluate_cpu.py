"""Consume only P57-B's completed raw groups using the frozen CPU reconstruction."""
from collections import Counter
import os
from pathlib import Path
import time

from eval45 import Matcher, add_structures
from pipeline30 import choose_cpus
from supervised_pipeline46 import Pipeline

from common import ARMS, DATA, HERE, PLAN, RUNS, dump, read


def await_cell(path):
    deadline=time.monotonic()+PLAN["gpu_max_seconds"]+90
    while not (path/"decode_timing.json").exists():
        receipt=HERE/"logs/gpu_invocation.json"
        if receipt.exists() and read(receipt)["exit_code"]:
            return False
        if time.monotonic()>deadline:
            raise TimeoutError(str(path))
        time.sleep(.5)
    return True


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    requests=read(DATA/"requests.json")
    cpus=choose_cpus(12,PLAN["cpu_workers"])
    assert len(cpus)==24
    os.sched_setaffinity(0,set(cpus))
    matcher=Matcher()
    pool=None
    completed=[]
    began=time.monotonic()
    try:
        for j,arm in enumerate(ARMS):
            for decode in (("C0","C2") if j%2==0 else ("C2","C0")):
                loc=RUNS/arm/decode
                if not await_cell(loc):
                    dump(DATA/"cpu_recon_receipt.json",dict(status="INCOMPLETE_GPU",completed=completed,
                         elapsed_s=time.monotonic()-began,workers=24))
                    return
                if pool is None:
                    pool=Pipeline(HERE/"runtime"/"evaluation",24,48,cpus)
                raw=read(loc/"raw.json")
                assert [r["request_id"] for r in raw]==[r["request_id"] for r in requests]
                start=time.monotonic()
                for row in raw:
                    pool.send(loc/"reconstruction",row)
                out=sorted(pool.drain(),key=lambda r:r["candidate_id"])
                dt=time.monotonic()-start
                assert len(out)==len(requests) and [x["sample_id"] for x in out]==[x["sample_id"] for x in raw]
                dump(loc/"reconstruction.json",out)
                add_structures(out,loc,matcher)
                bucket=Counter(x["status"] for x in out)
                cpu=dict(seconds=dt,workers=24,worker_service_s=sum(x["worker_cpu_s"] for x in out),status=dict(bucket),
                         native_watchdog_events=pool.events.copy(),match_s=read(loc/"matching.json")["matching_wall_s"])
                dump(loc/"cpu_timing.json",cpu)
                completed.append(dict(arm=arm,decode=decode,n=len(out),unique=sum(x["unique"] for x in out),
                                      raw_reasonable=sum(x["reasonable"] for x in out),status=dict(bucket),seconds=dt))
                print("CPU CELL",completed[-1],flush=True)
    finally:
        if pool is not None:
            pool.close()
    dump(DATA/"cpu_recon_receipt.json",dict(status="PASS",completed=completed,elapsed_s=time.monotonic()-began,workers=24))


if __name__=="__main__":
    main()
