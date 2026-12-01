"""Consume complete generated cohorts using the same frozen CPU reconstruction."""
from pathlib import Path
import os
import time

from common36 import RUN,HERE,DATA,PLAN,read,dump
from labels36 import Pipeline,choose_cpus


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    queue=Pipeline(HERE/"runtime/evaluation",PLAN["cpu_workers"],PLAN["cpu_workers"]*2,
                            choose_cpus(0,PLAN["cpu_workers"]))
    done=set()
    try:
        while True:
            for filename in sorted((RUN/"pilot").glob("*/*/*/all_raw.json")):
                if filename in done:
                    continue
                t=time.monotonic()
                out=filename.parent
                rr=read(filename)
                assert len(rr)==PLAN["eval_conditions"]*PLAN["samples_per_eval_condition"]
                for r in rr:
                    queue.send(out/"endpoint",r)
                result=queue.drain()
                assert len(result)==len(rr)
                for r in result:
                    r["evidence_dir"]=str((out/"endpoint").relative_to(HERE))
                dump(out/"outcomes.json",result)
                dump(out/"cpu_timing.json",dict(wall_s=time.monotonic()-t,workers=PLAN["cpu_workers"],
                    cpu_s=sum(r["worker_cpu_s"] for r in result),warm_s=queue.warm_seconds))
                done.add(filename)
                print(out.relative_to(HERE),len(rr),sum(r["reasonable"] for r in result),flush=True)
            status=HERE/"logs/student_exit.txt"
            if status.exists():
                code=int(status.read_text())
                if code!=0:
                    raise RuntimeError("Student GPU job did not complete; evaluated all available raw cohorts")
                expected=10
                e=read(DATA/"equal_hours_receipt.json")
                if e["passed"]:
                    expected+=2*sum(row["step"]!=PLAN["updates"] for row in e["chosen"].values())
                if len(done)!=expected:
                    raise RuntimeError(f"Generated cohorts {len(done)}/{expected}")
                dump(DATA/"eval_cpu_receipt.json",dict(cohorts=len(done),workers=PLAN["cpu_workers"],warm_s=queue.warm_seconds))
                return
            time.sleep(2)
    finally:
        queue.close()


if __name__=="__main__":
    main()
