"""Guarded launch, measured budget, frozen training order, durable completion receipts."""
import math
import os
import subprocess
import sys
import time

from gpu44 import snapshot
from resources49 import guard
from study49 import DATA,HERE,PLAN,RUNS,active_arms,data,dump


def main():
    subprocess.run(["sha256sum","--quiet","-c","config/execution.sha256"],cwd=HERE,check=True)
    approval=data(DATA/"gpu_authorization.json")
    start=time.monotonic()
    end=start+PLAN["planning_ceiling_s"]
    os.environ.update(CUDA_VISIBLE_DEVICES=approval["uuid"],P49_GPU_DEADLINE=str(end))
    initial=None
    status="STOP"
    phases=[]

    def call(label,script,*args):
        guard(empty=True)
        limit=end-time.monotonic()-9
        if limit<=0:
            raise TimeoutError("P49 no remaining held-card budget")
        now=time.monotonic()
        with (HERE/"logs"/f"gpu_{label}.log").open("x") as log:
            subprocess.run(["timeout","--signal=TERM","--kill-after=4",str(limit),sys.executable,"-u",
                   str(HERE/"src"/script),*args],stdout=log,stderr=subprocess.STDOUT,check=True)
        phases.append(dict(label=label,wall_s=time.monotonic()-now))
        print(label,"PASS",flush=True)

    try:
        initial=guard(empty=True)
        for a in ("M3","M4"):
            call(f"bench_train_{a}","train49.py",a,"--smoke")
            call(f"bench_sample_{a}","sample49.py",a,"--smoke")
        measured={a:data(RUNS/f"smoke_{a}/receipt.json")["counts"]["step_s"]/PLAN["smoke_updates"] for a in ("M3","M4")}
        sampling={a:{d:data(RUNS/f"smoke/{a}/{d}/decode_timing.json")["seconds"]/PLAN["smoke_requests"] for d in ("C0","C2")}
                  for a in ("M3","M4")}
        so_far=time.monotonic()-start
        forecast=lambda n:60*math.ceil((so_far+2.5*(max(measured.values())*4000+
             max(seconds for by_arm in sampling.values() for seconds in by_arm.values())*14*n)+1200)/60)
        count=500 if forecast(500)<=PLAN["planning_ceiling_s"] else 300
        bound=forecast(count)
        budget=dict(status="PASS" if bound<=PLAN["planning_ceiling_s"] else "STOP",requests=count,
            planned_hard_ceiling_s=PLAN["planning_ceiling_s"],benchmark_held_s=so_far,
            actual_bound_s=bound,forecast500_s=forecast(500),forecast300_s=forecast(300),
            measured_s_per_step=measured,measured_s_per_request=sampling)
        dump(DATA/"measured_budget.json",budget)
        if budget["status"]!="PASS":
            raise TimeoutError("Both frozen sample sizes exceed measured budget gate")
        end=start+bound
        os.environ["P49_GPU_DEADLINE"]=str(end)
        for a in ("M3","M4"):
            call(f"train_{a}","train49.py",a)
        call("validation","validate49.py")
        for a in active_arms():
            call(f"sample_{a}","sample49.py",a)
        guard(empty=True)
        status="PASS"
    except Exception as exc:
        dump(DATA/"gpu_failure.json",dict(status="STOP",reason=repr(exc),completed=phases))
        raise
    finally:
        state=snapshot()
        final=[p for p in state["processes"] if p["uuid"]==approval["uuid"]]
        held=time.monotonic()-start if initial is not None else 0.
        dump(DATA/"gpu_receipt.json",dict(status=status,held_s=held,host=approval["host"],uuid=approval["uuid"],
             index=approval["index"],initial=initial,target_processes_at_exit=final,completed=phases))


if __name__=="__main__":
    main()
