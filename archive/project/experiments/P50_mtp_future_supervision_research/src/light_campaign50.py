"""Serial held-card benchmark-and-Pilot controller with fresh paired generation."""
import math
import os
import subprocess
import sys
import time

from resources50 import guard, snapshot
from study50 import ARMS, DATA, HERE, PLAN, RUNS, data, dump


def run(stage, variants):
    receipt=DATA/f"{stage}_gpu_receipt.json"
    assert not receipt.exists()
    subprocess.run(["sha256sum","--quiet","-c",f"config/{stage}_execution.sha256"],cwd=HERE,check=True)
    prior=[data(p) for p in DATA.glob("*_gpu_receipt.json")]
    prior.extend(data(p) for p in HERE.glob("*/attempt_*/*_gpu_receipt.json"))
    spent=sum(p["held_s"] for p in prior)
    authorization=data(DATA/"gpu_authorization.json")
    cap=min(PLAN["planning_ceiling_s"]-sum(p["held_s"] for p in prior if p["stage"]==stage),PLAN["campaign_ceiling_s"]-spent)
    begin=time.monotonic()
    end=begin+cap
    os.environ.update(CUDA_VISIBLE_DEVICES=authorization["uuid"],P50_DEADLINE=str(end))
    status="STOP"
    first=None
    phases=[]

    def call(label, script, *args):
        fresh=guard(empty=True)
        limit=end-time.monotonic()-9
        if limit<=0:
            raise TimeoutError("P50 no held-card time for subprocess")
        t=time.monotonic()
        try:
            with (HERE/"logs"/f"{stage}_{label}.log").open("x") as f:
                subprocess.run(["timeout","--signal=TERM","--kill-after=4",str(limit),sys.executable,"-u",
                    str(HERE/"src"/script),*args],stdout=f,stderr=subprocess.STDOUT,check=True)
        except BaseException:
            phases.append(dict(label=label,status="FAIL",seconds=time.monotonic()-t,prelaunch=fresh))
            raise
        phases.append(dict(label=label,status="PASS",seconds=time.monotonic()-t,prelaunch=fresh))
        dump(DATA/f"{stage}_gpu_progress.json",phases)
        print(stage,label,"PASS",flush=True)

    try:
        first=guard(empty=True)
        for a in variants:
            call(f"smoke_train_{a}","light_driver50.py","train",a,"--smoke")
            call(f"smoke_sample_{a}","light_driver50.py","sample",a,"--smoke")
        train={a:data(RUNS/f"smoke_{a}/receipt.json")["counts"]["step_s"]/PLAN["smoke_updates"] for a in variants}
        decode={a:{d:data(RUNS/"smoke"/a/d/"decode_timing.json")["seconds"]/PLAN["smoke_requests"]
                for d in ("C0","C2")} for a in variants}
        initial_common=not (DATA/"common_budget.json").exists()
        controls=list(ARMS) if initial_common else []
        elapsed=time.monotonic()-begin
        # Include possible distinct active-clock arms, a two-fold bound, and fixed cold-start allowance.
        def forecast(n):
            seconds=elapsed+2*(sum(train.values())*PLAN["updates"]+
                2*n*(len(variants)*2+len(controls))*max(v for a in decode.values() for v in a.values()))+600
            return int(60*math.ceil(seconds/60))
        n=(500 if forecast(500)<=cap else 300) if initial_common else data(DATA/"common_budget.json")["requests"]
        bound=forecast(n)
        dump(DATA/f"{stage}_measured_budget.json",dict(smoke_held_s=elapsed,seconds_per_update=train,
            seconds_per_request=decode,requests=n,forecast300_s=forecast(300),forecast500_s=forecast(500),
            frozen_bound_s=bound,hard_cap_s=cap))
        if bound>cap:
            raise TimeoutError("Measured forecast exceeds P50 per-stage or campaign cap")
        if initial_common:
            dump(DATA/"common_budget.json",dict(requests=n,source=stage,roster="first n from requests.json"))
        end=begin+bound
        os.environ["P50_DEADLINE"]=str(end)
        arms=controls.copy()
        for a in variants:
            call(f"train_{a}","light_driver50.py","train",a)
            match=data(RUNS/a/"receipt.json")["time_match"]
            arms.append(a)
            if match["approximate"] and match["step"]!=PLAN["updates"]:
                arms.append(f"{a}_clock")
        dump(DATA/f"{stage}_arms.json",arms)
        call("validation","light_driver50.py","validate",*arms)
        for a in arms:
            call(f"sample_{a}","light_driver50.py","sample",a)
        guard(empty=True)
        status="PASS"
    except BaseException as exc:
        dump(DATA/f"{stage}_gpu_failure.json",dict(reason=repr(exc),phases=phases))
        raise
    finally:
        held=time.monotonic()-begin if first is not None else 0.
        dump(receipt,dict(stage=stage,status=status,held_s=held,gpu_hours=held/3600,
            initial=first,exit=snapshot(),phases=phases,host=authorization["host"],uuid=authorization["uuid"],
            index=authorization["index"]))


if __name__=="__main__":
    run(sys.argv[1],sys.argv[2:])
