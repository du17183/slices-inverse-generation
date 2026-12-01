"""Use a single originally idle card, without reruns or cross-card fallback."""
import argparse
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from data44 import *
from gpu44 import snapshot, verify_inputs


def main():
    verify_inputs()
    if (D/"gpu_start.json").exists():
        raise FileExistsError("Prior P44 attempt exists")
    assert socket.gethostname()=="compute-1"
    open_view=snapshot()
    used={x["uuid"] for x in open_view["processes"]}
    free=[x for x in open_view["cards"] if x["name"]=="NVIDIA H20" and x["used_mib"]<=1
          and x["util_pct"]==0 and x["uuid"] not in used]
    previous_path=D/"pre_cuda_attempt_001/gpu_receipt.json"
    previous=data(previous_path) if previous_path.is_file() else None
    debt=previous["held_s"] if previous else 0.
    if previous:
        assert previous["status"]=="STOP" and previous["subprocesses"]==[]
        free=[x for x in free if x["uuid"]==previous["card"]["uuid"]]
    if not free:
        dump(D/"gpu_unavailable.json",open_view)
        raise RuntimeError("No idle H20")
    card=sorted(free,key=lambda x:x["index"])[0]
    dump(D/"gpu_start.json",dict(authorization="config/user_protocol.md",host=socket.gethostname(),
                                  selected=card,snapshot=open_view,prior_conservative_seconds=debt))
    started=time.time()
    uid=card["uuid"]
    environment={**os.environ,"P44_GPU_UUID":uid,"P44_START":str(started-debt),"CUDA_VISIBLE_DEVICES":uid}
    ran=[]
    try:
        for script in ("train44","sample44"):
            for arm in ARMS:
                remaining=PLAN["held_seconds_cap"]-(time.time()-started+debt)
                if remaining<=0:
                    raise TimeoutError("P44 budget expired before child")
                log=HERE/"logs"/f"{script}_{arm}.log"
                t=time.time()
                with log.open("x") as f:
                    subprocess.run(["timeout","--signal=TERM","--kill-after=5",f"{remaining:.2f}",
                            sys.executable,"-u",str(HERE/"src"/f"{script}.py"),arm],
                            env=environment,stdout=f,stderr=subprocess.STDOUT,check=True)
                ran.append(dict(script=script,arm=arm,wall_s=time.time()-t,log=str(log.relative_to(HERE))))
                print(script,arm,"finished",ran[-1]["wall_s"],flush=True)
        status="PASS"
    except BaseException as e:
        status="STOP"
        dump(D/"gpu_failure.json",dict(reason=repr(e),completed=ran,elapsed_s=time.time()-started))
        raise
    finally:
        stopped=time.time()
        end=snapshot()
        dump(D/"gpu_receipt.json",dict(card=card,started=started,ended=stopped,held_s=stopped-started, prior_conservative_seconds=debt,
           gpu_hours=(stopped-started)/3600, conservative_cumulative_gpu_hours=(stopped-started+debt)/3600,status=status,subprocesses=ran,exit_snapshot=end))


if __name__=="__main__":
    main()
