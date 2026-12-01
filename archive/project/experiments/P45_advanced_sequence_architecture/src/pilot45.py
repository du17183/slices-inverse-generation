"""Single H20 controller, stage and budget isolation."""
import argparse
import os
import socket
import subprocess
import sys
import time

from gpu44 import snapshot
from data45 import *


def main(phase):
    assert socket.gethostname()=="compute-1"
    for fn in ("prereg","execution"):
        subprocess.run(["sha256sum","--quiet","-c",f"config/{fn}.sha256"],cwd=HERE,check=True)
    for n,h in data(D/"source_lock.json").items():
        assert sha(ROOT/n)==h,n
    assert data(D/"preflight.json")["status"]=="PASS"
    initial=snapshot()
    foreign={r["uuid"] for r in initial["processes"]}
    free=[r for r in initial["cards"] if r["name"]=="NVIDIA H20" and r["used_mib"]<=1
          and r["util_pct"]==0 and r["uuid"] not in foreign]
    if phase=="ea":
        first=data(D/"base_gpu_receipt.json")
        assert first["status"]=="PASS" and data(D/"base_results.json")["ea_allowed"]
        debt=first["total_seconds"]
        free=[q for q in free if q["uuid"]==first["card"]["uuid"]]
        items=[("train","M4"),("sample","M4")]
    else:
        debt=0.
        items=[("train","bench"),*[("train",a) for a in ("M0",*PLAN["train_arms"])],
                *[("sample",a) for a in PLAN["eval_arms"]]]
    if not free:
        dump(D/f"{phase}_no_idle.json",initial)
        raise RuntimeError("No available exclusive H20")
    card=min(free,key=lambda x:x["index"])
    started=time.time()
    env={**os.environ,"CUDA_VISIBLE_DEVICES":card["uuid"],"P45_GPU_START":str(started-debt)}
    receipt=D/f"{phase}_gpu_receipt.json"
    items_done=[]
    dump(D/f"{phase}_gpu_start.json",dict(card=card,snapshot=initial,time=started,previous_seconds=debt))
    state="STOP"
    try:
        for u,a in items:
            ts=time.time()
            balance=PLAN["gpu_cap_s"]-(ts-started+debt)
            if balance<=0:
                raise TimeoutError("GPU budget")
            p=HERE/"logs"/f"{u}_{a}.log"
            with p.open("x") as f:
                subprocess.run(["timeout","--signal=TERM","--kill-after=4",f"{balance:.3f}",
                                sys.executable,"-u",str(HERE/"src"/f"{u}45.py"),a],
                               env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
            items_done.append(dict(task=u,arm=a,elapsed=time.time()-ts))
            print(items_done[-1],flush=True)
        state="PASS"
    except BaseException as e:
        dump(D/f"{phase}_gpu_failure.json",dict(reason=repr(e),items_done=items_done))
        raise
    finally:
        ended=time.time()
        dump(receipt,dict(status=state,card=card,elapsed=ended-started,total_seconds=ended-started+debt,
                          completed=items_done,exit_snapshot=snapshot()))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("base","ea"))
    main(p.parse_args().phase)
