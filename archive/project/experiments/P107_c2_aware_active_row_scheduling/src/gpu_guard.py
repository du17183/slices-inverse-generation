"""Run on one shared, explicitly authorized compute-2 H20 with a monotonic budget."""
import csv
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime,timezone
from common107 import *

GPU_FIELDS="index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu"
CARDS={0,6}
PROTECTED=5400
PHASES={"smoke":360,"formal":4680}

def now():
    return datetime.now(timezone.utc).isoformat()

def capture(args,timeout=12):
    return subprocess.run(args,check=False,timeout=timeout,capture_output=True,text=True)

def query():
    x=capture(["nvidia-smi",f"--query-gpu={GPU_FIELDS}","--format=csv,noheader,nounits"])
    x.check_returncode()
    opts=[]
    for cells in csv.reader(x.stdout.splitlines(),skipinitialspace=True):
        i,uid,name,mem,used,free,util,temp=cells
        if int(i) in CARDS and "H20" in name:
            opts.append(dict(index=int(i),uuid=uid,name=name,total_mib=int(mem),used_mib=int(used),free_mib=int(free),
                             utilization=int(util),temperature=int(temp),utc=now()))
    return opts

def apps():
    command=["nvidia-smi","--query-compute-apps=gpu_uuid,pid,process_name,used_memory","--format=csv,noheader"]
    return capture(command).stdout.strip()

def preflight():
    if socket.gethostname().split(".")[0]!="compute-2":
        raise RuntimeError("Wrong host")
    if read(MANIFEST/"cpu_gate.json")["result"]!="PASS":raise RuntimeError("CPU gate not met")
    for n,cmd in [
       ("hostname",["hostname"]),("nvidia_smi",["nvidia-smi"]),("nvidia_list",["nvidia-smi","-L"]),
       ("pmon",["nvidia-smi","pmon","-c","1"]),("lscpu",["lscpu"]),("ram",["free","-h"]),("disk",["df","-h",str(HERE)])]:
        r=capture(cmd)
        (LOG/f"preflight_{n}.txt").write_text(r.stdout+r.stderr)
        if n in {"nvidia_smi","nvidia_list"}:r.check_returncode()
    statuses=query()
    usable=[r for r in statuses if r["free_mib"]>=8192]
    if not usable:
        raise RuntimeError("GPU0/6 lack 8192 MiB for safe shared operation")
    card=min(usable,key=lambda x:(x["utilization"],x["used_mib"],x["index"]))
    save(MANIFEST/"resource_preflight.json",dict(utc=now(),shared=True,candidates=statuses,selected=card,
        all_external_apps=apps(),hard_cap_gpu_sec=PROTECTED,expected_fairness="all candidates same device"))
    return card

def stop(process):
    if process.poll() is not None:
        return
    os.killpg(process.pid,signal.SIGTERM)
    try:process.wait(timeout=4)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid,signal.SIGKILL)
        process.wait(timeout=4)

def present(pid, text):
    return any(len(parts)>1 and parts[1].strip()==str(pid) for parts in csv.reader(text.splitlines()))

def guard(mode, card):
    out=LOG/f"{mode}_gpu.log"
    measures=LOG/f"{mode}_gpu_snapshots.jsonl"
    active=read(MANIFEST/"gpu_ledger.json") if (MANIFEST/"gpu_ledger.json").exists() else []
    assert not any(x["stage"]==mode for x in active), "This phase already has an immutable receipt"
    cap=min(PHASES[mode],PROTECTED-sum(x["gpu_held_s"] for x in active)-8)
    assert cap>0
    if mode=="formal":
        assert read(MANIFEST/"gpu_smoke_result.json")["status"]=="PASS"
        assert card["uuid"]==active[0]["uuid"]
    env=os.environ|dict(CUDA_VISIBLE_DEVICES=card["uuid"],P107_LEASE="authorized")
    started=time.monotonic()
    begin=now()
    team_start=os.times()
    tripped=threading.Event()
    with out.open("x") as handle, measures.open("x",buffering=1) as snaps:
        p=subprocess.Popen([sys.executable,"-u",str(HERE/"src/benchmark.py"),mode],env=env,stdout=handle,
                           stderr=subprocess.STDOUT,start_new_session=True,cwd=HERE)
        print(mode,card["index"],card["uuid"],p.pid,flush=True)
        def emergency():
            tripped.set()
            stop(p)
        timer=threading.Timer(cap-10,emergency)
        timer.daemon=True
        timer.start()
        try:
            last_poll=started-15
            while p.poll() is None:
                elapsed=time.monotonic()-started
                if elapsed>=cap-9:
                    emergency()
                    break
                if time.monotonic()-last_poll>=12:
                    try:
                        snapshot=next(v for v in query() if v["uuid"]==card["uuid"])
                        snaps.write(json.dumps(dict(stage=mode,elapsed_s=elapsed,card=snapshot,apps=apps()))+"\n")
                    except (subprocess.SubprocessError,StopIteration) as err:
                        snaps.write(json.dumps(dict(stage=mode,elapsed_s=elapsed,telemetry_error=repr(err)))+"\n")
                    last_poll=time.monotonic()
                time.sleep(.25)
        finally:
            timer.cancel()
            if p.poll() is None:stop(p)
        after=apps()
        if present(p.pid,after):
            after=apps()
            if present(p.pid,after):
                snaps.write(json.dumps(dict(stage=mode,release_check="STILL_LISTED",apps=after))+"\n")
        ended=time.monotonic()
        snaps.write(json.dumps(dict(stage=mode,release_check=not present(p.pid,after),apps=after))+"\n")
    times=os.times()
    item=dict(stage=mode,host="compute-2",physical_gpu=card["index"],uuid=card["uuid"],utc_start=begin,utc_end=now(),
              gpu_held_s=ended-started,gpu_h=(ended-started)/3600,
              child_cpu_s=(times.children_user+times.children_system-team_start.children_user-team_start.children_system),
              exit=p.returncode,timed_out=tripped.is_set(),released=not present(p.pid,after),hard_cap_s=cap,
              note="whole child lease incl. cold load, diagnostics, per-phase output")
    active.append(item)
    save(MANIFEST/"gpu_ledger.json",active)
    emit(REPORT/"P107_gpu_resource_ledger.csv",active)
    return p.returncode==0 and not tripped.is_set() and item["released"] and sum(x["gpu_held_s"] for x in active)<=PROTECTED

if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="preflight":preflight()
    else:
        assert mode in PHASES
        card=read(MANIFEST/"resource_preflight.json")["selected"]
        known=next(x for x in query() if x["uuid"]==card["uuid"])
        assert known["free_mib"]>=8192
        raise SystemExit(not guard(mode,card))

