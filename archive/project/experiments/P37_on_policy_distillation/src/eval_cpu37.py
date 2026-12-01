"""Consume complete generated cohorts with the frozen P30/P17 CPU pipeline."""
import sys
from pathlib import Path
_root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(_root/"repositories/SLICES-v4.0.2/src"))
import slices.core

import os
import time
from common37 import HERE,DATA,RUN,PLAN,read,dump
from pipeline30 import Pipeline,choose_cpus


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    rt=HERE/"runtime"/"evaluation"
    p=Pipeline(rt,PLAN["workers"],2*PLAN["workers"],choose_cpus(0,PLAN["workers"]))
    seen=set()
    try:
        while True:
            dirs=[r.parent for r in (RUN/"evaluation").glob("*/*/generation.json") if r.parent not in seen]
            for path in sorted(dirs,key=lambda r:read(r/"generation.json")["began_monotonic"]):
                start=time.monotonic()
                raw=read(path/"raw.json")
                assert len(raw)==PLAN["eval_groups"]*PLAN["eval_repeat"]
                for rec in raw:
                    p.send(path/"endpoint",rec)
                complete=p.drain()
                end=time.monotonic()
                assert len(complete)==len(raw)
                for r in complete:
                    r["evidence_dir"]=str((path/"endpoint").relative_to(HERE))
                dump(path/"outcomes.json",complete)
                dump(path/"cpu_timing.json",dict(cold_warm_s=p.warm_seconds,wall_s=end-start,
                    cpu_service_s=sum(r["worker_cpu_s"] for r in complete),
                    queue_wall_from_sample_s=end-read(path/"generation.json")["began_monotonic"]))
                print(path.relative_to(HERE),len(complete),sum(r["reasonable"] for r in complete),flush=True)
                seen.add(path)
            if (HERE/"logs/eval_gpu_exit.txt").exists():
                status=int((HERE/"logs/eval_gpu_exit.txt").read_text())
                if status:
                    raise RuntimeError("GPU evaluation halted")
                if len(seen)==10:
                    dump(DATA/"eval_cpu_receipt.json",dict(cohorts=len(seen),workers=PLAN["workers"],warm_s=p.warm_seconds))
                    return
            time.sleep(1)
    finally:
        p.close()


if __name__=="__main__":
    main()
