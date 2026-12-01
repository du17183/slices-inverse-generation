"""Run fixed CPU and GPU lane queues without charging other jobs to P87."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo
from common87 import *

def state(message):
    f=ROOT/"runtime/stage.txt"
    t=f.with_suffix(".partial")
    t.write_text(f"{datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')} {message}\n")
    t.replace(f)
    print(message,flush=True)

def command(args,log,python=sys.executable):
    output=open(log,"a")
    try:
        return subprocess.Popen([python,"-u",*args],cwd=ROOT,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
    finally:
        output.close()

def run_cpu(seed,stage,phase):
    return command(["src/cpu87.py",stage,str(seed),phase],directory(seed)/"logs"/f"{phase}_{stage}.log",
                   os.environ["ALIGNN_PY"] if stage=="alignn" else sys.executable)

def panel_config(seed,phase):
    d=directory(seed)/phase/"configs"
    return read(d/"cases.json"),read(d/"execution_lock.json")

def gpu_lane(phase,seeds,card):
    # A predecessor's independent lease can finish without the old supervisor.
    ledger=ROOT/"logs/gpu_budget.json"
    while ledger.exists() and any(q["card"]==card and q["status"] is None for q in read(ledger)):
        time.sleep(2)
    for seed in seeds:
        base=directory(seed)
        cases,lock=panel_config(seed,phase)
        work={k:v for k,v in cases.items() if v["card"]==card}
        if not work or all((base/phase/"generation"/k/"done.json").exists() for k in work):
            continue
        n=lock["requests_per_case"]
        factor=10 if phase!="c0" else 9
        if phase=="budget":
            factor=10
        cap=math.ceil(85+len(work)*(n/20*factor+10))
        q=command(["src/lease87.py",str(card),str(cap),"diagnostic" if phase=="diag" else "generate",str(seed),phase],base/"logs"/f"{phase}_gpu{card}.log")
        rc=q.wait()
        if rc:
            dump(base/phase/f"gpu{card}_failure.json",dict(exit=rc,seed=seed,phase=phase,cases=list(work),reserved_s=cap))

def evaluate(phase,seeds):
    seeds=[s for s in seeds if (directory(s)/phase/"configs/cases.json").exists()]
    if not seeds:
        return []
    state(f"RUN {phase} {seeds}")
    cpu={}
    recon=[]
    for s in seeds:
        cases,l=panel_config(s,phase)
        d=directory(s)/phase
        if not cases or (d/"analysis/cpu_receipt.json").exists():
            continue
        jobs=[]
        if not (d/"reconstruction/formal_receipt.json").exists():
            recon.append(s)
        if not (d/"evaluators/receipt_87.json").exists():
            jobs.append(run_cpu(s,"alignn",phase))
        cpu[s]=jobs
    merged=command(["src/reconstruct87.py",phase,*map(str,recon)],ROOT/"logs"/f"{phase}_shared_reconstruction.log") if recon else None
    with ThreadPoolExecutor(max_workers=2) as pool:
        fs=[pool.submit(gpu_lane,phase,seeds,k) for k in (0,6)]
        for f in fs:
            f.result()
    def absent_generation(s):
        d=directory(s)/phase
        cases,lock=panel_config(s,phase)
        return [k for k in cases if not (d/"generation"/k/"done.json").exists()]
    if merged:
        if any(absent_generation(s) for s in recon) and merged.poll() is None:
            merged.terminate()
        if merged.wait():
            for s in recon:
                if not absent_generation(s) and not (directory(s)/phase/"reconstruction/formal_receipt.json").exists():
                    cpu[s].append(run_cpu(s,"reconstruction",phase))
    done=[]
    stats={}
    for s in seeds:
        d=directory(s)/phase
        cases,lock=panel_config(s,phase)
        if not cases:
            continue
        absent=absent_generation(s)
        if absent:
            for q in cpu.get(s,[]):
                if q.poll() is None:
                    q.terminate()
                q.wait()
            dump(d/"panel_blocked.json",dict(missing=absent,expected_n=lock["requests_per_case"]))
            continue
        result=[q.wait() for q in cpu.get(s,[])]
        if any(result):
            dump(d/"panel_blocked.json",dict(worker_exit=result))
            continue
        if not (d/"analysis/cpu_receipt.json").exists():
            stats[s]=run_cpu(s,"statistics",phase)
        else:
            done.append(s)
    for s,q in stats.items():
        if q.wait()==0:
            done.append(s)
        else:
            dump(directory(s)/phase/"panel_blocked.json",dict(reason="STATISTICS",exit=q.returncode))
    dump(ROOT/"manifests"/f"{phase}_completed.json",sorted(done))
    return sorted(done)

def freeze(phase,seeds):
    for seed in seeds:
        l=directory(seed)/"logs"/f"{phase}_freeze.log"
        rc=command(["src/panels87.py",str(seed),phase],l).wait()
        if rc:
            dump(directory(seed)/f"{phase}_freeze_blocked.json",dict(phase=phase,rc=rc))

def held():
    p=ROOT/"logs/gpu_budget.json"
    return sum(q.get("wall_s",q["reserved_s"]) for q in read(p)) if p.exists() else 0.

def main():
    freeze("dev",RUNS)
    dev=evaluate("dev",RUNS)
    freeze("test",dev)
    tests=evaluate("test",dev)
    budgets=evaluate("budget",tests)
    c0_cap=2*3*85+sum(100/20*9*7 for _ in tests)
    if held()+c0_cap+120<AUTH["max_gpu_seconds"]:
        evaluate("c0",tests)
    else:
        dump(ROOT/"manifests/c0_completed.json",[])
    state("STATS MAIN")
    rc=command(["src/report87.py","main"],ROOT/"logs/report_main.log").wait()
    if rc:
        raise RuntimeError(f"Main paired report failed {rc}")
    state("MECHANISM")
    rc=command(["src/mechanism87.py"],ROOT/"logs/mechanism.log").wait()
    if rc:
        dump(ROOT/"manifests/mechanism_blocked.json",dict(exit=rc))
    rc=command(["src/report87.py","final"],ROOT/"logs/report_final.log").wait()
    if rc:
        raise RuntimeError(f"Final reports failed {rc}")
    state("COMPLETE")
    rc=command(["src/seal87.py"],ROOT/"logs/seal.log").wait()
    if rc:
        raise RuntimeError(f"Seal failed {rc}")

if __name__=="__main__":
    try:
        main()
    except Exception:
        state("STOP")
        raise
