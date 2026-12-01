"""Run only P100 workers on GPUs 0 and 6, timing wall time conservatively."""
import argparse
import fcntl
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

from common100 import *

CARDS={0:"GPU-REDACTED",6:"GPU-REDACTED"}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("capture","train","combine","test"))
    args=parser.parse_args()
    assert socket.gethostname()=="compute-2"
    assert read(M/"split_receipt.json")["status"]=="PASS"
    if args.stage in ("train","combine","test"):
        assert read(M/"mechanism_gate.json")["status"]=="PASS"
    if args.stage=="test":
        assert (M/"heldout_lock.json").is_file()
    with (M/"resource.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(args.stage)

def execute(stage):
    old=sorted((HOME/"logs").glob("lease_*_card*.json"))
    receipts=[read(p) for p in old]
    used=sum(r["wall_s"] for r in receipts)
    assert used<CFG["gpu_cap_total_s"]
    tasks={}
    stage_file="capture100.py" if stage=="capture" else "train100.py"
    for card,uuid in CARDS.items():
        if any(r["stage"]==stage and r["card"]==card and r["returncode"]==0 for r in receipts):
            continue
        q=subprocess.check_output(["nvidia-smi","-i",str(card),
                 "--query-gpu=uuid,memory.free,name","--format=csv,noheader,nounits"],text=True).strip()
        observed,mem,name=(x.strip() for x in q.split(","))
        assert (observed==uuid and "H20" in name and int(mem)>6000),(card,q)
        budget_phase="train" if stage=="combine" else stage
        equivalent=("train","combine") if budget_phase=="train" else (stage,)
        cap=int(CFG["caps_wall_per_card_s"][budget_phase]-
                sum(r["wall_s"] for r in receipts if r["stage"] in equivalent and r["card"]==card)-5)
        assert cap>=15
        tasks[card]=(uuid,cap,q)
    assert used+sum(cap+5 for _,cap,_ in tasks.values())<=CFG["gpu_cap_total_s"],(used,tasks)
    jobs={}
    def stop(*_args):
        for process,*_ in jobs.values():
            if process.poll() is None:
                process.terminate()
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    tag=time.time_ns()
    for card,(uuid,cap,q) in tasks.items():
        out=HOME/f"logs/{stage}_{tag}_card{card}.log"
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,P100_PHYS=str(card),P100_STAGE=stage,CUBLAS_WORKSPACE_CONFIG=":4096:8")
        launch=[sys.executable,"-B",str(HOME/"src"/stage_file),"--card",str(card)]
        report=M/f"{stage}_card{card}.json"
        clock=time.monotonic()
        with out.open("xb") as f:
            process=subprocess.Popen(["timeout","--kill-after=3",str(cap),*launch],stdout=f,stderr=subprocess.STDOUT,env=env)
        jobs[card]=(process,clock,uuid,q,str(out.relative_to(HOME)),cap)
    failures=[]
    while jobs:
        for card,(process,start,uuid,q,log,cap) in list(jobs.items()):
            result=process.poll()
            if result is None:
                continue
            wall=time.monotonic()-start
            assert wall<cap+6,(cap,wall)
            receipt=dict(stage=stage,card=card,uuid=uuid,wall_s=wall,gpu_h=wall/3600,
                          returncode=result,log=log,preflight=q,pid=process.pid,hard_timeout_s=cap)
            dump(HOME/f"logs/lease_{stage}_{tag}_card{card}.json",receipt)
            print(receipt,flush=True)
            if result: failures.append(receipt)
            del jobs[card]
        if jobs:
            time.sleep(.25)
    if failures:
        raise SystemExit(1)

if __name__=="__main__":
    main()
