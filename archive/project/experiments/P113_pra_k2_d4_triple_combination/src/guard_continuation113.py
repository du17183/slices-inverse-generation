"""Guard the original physical card following a host-wide query timeout."""
from datetime import datetime, timezone
import os
import signal
import socket
import subprocess
import sys
import time

from b2_guard import terminate
from core113 import *


def read_apps(uuid):
    cmd=["nvidia-smi","-i",uuid,"--query-compute-apps=gpu_uuid,pid,used_memory","--format=csv,noheader,nounits"]
    out=subprocess.run(cmd,check=True,text=True,capture_output=True,timeout=5).stdout
    rows_=[]
    for line in out.strip().splitlines():
        a,pid,mib=[x.strip() for x in line.split(",")]
        if a!=uuid:
            raise ValueError("Application was returned for a different card")
        rows_.append(dict(uuid=a,pid=int(pid),mib=int(mib)))
    return rows_


def gpu(uuid):
    cmd=["nvidia-smi","-i",uuid,"--query-gpu=index,uuid,name,memory.used,memory.free,utilization.gpu","--format=csv,noheader,nounits"]
    out=subprocess.run(cmd,check=True,text=True,capture_output=True,timeout=5).stdout
    i,u,name,used,free,utilization=[x.strip() for x in out.strip().split(",")]
    if u!=uuid or "H20" not in name:
        raise ValueError("Device identity changed")
    return dict(index=int(i),uuid=u,name=name,used_mib=int(used),free_mib=int(free),utilization=int(utilization))


def guarded_poll(process, uuid, deadline, events):
    try:
        active=read_apps(uuid)
    except subprocess.TimeoutExpired as exc:
        if process.poll() is not None:
            return
        os.killpg(process.pid,signal.SIGSTOP)
        events.write(f"{datetime.now(timezone.utc).isoformat()} PAUSED_OWN_JOB {exc!r}\n")
        if time.monotonic()>=deadline-8:
            raise TimeoutError("No safe monitoring retry within lease")
        active=read_apps(uuid)
        if any(x["pid"]!=process.pid for x in active):
            raise RuntimeError("RESOURCE_CONFLICT_DURING_POLL")
        os.killpg(process.pid,signal.SIGCONT)
        events.write(f"{datetime.now(timezone.utc).isoformat()} RESUMED_OWN_JOB\n")
    if any(x["pid"]!=process.pid for x in active):
        raise RuntimeError("RESOURCE_CONFLICT_DURING_POLL")


def main():
    assert socket.gethostname().split(".")[0]=="compute-2"
    protocol()
    checklist(H,M/"gpu_infrastructure_recovery.sha256")
    dst=M/"test_continuation_lease.json"
    assert not dst.exists()
    r=read(M/"test_recovery_lock.json")
    stopped=read(M/"test_lease.json")
    check(M/"test_lease.json",r["original_test_lease_sha256"])
    check(L/"test_gpu.log",r["original_log_sha256"])
    seconds=read(M/"experiment_lock.json")["gpu_seconds"]-stopped["seconds"]-read(M/"pilot_lease.json")["seconds"]
    assert seconds>0
    u=r["gpu"]["uuid"]
    try:
        card=gpu(u)
        pre=read_apps(u)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        save(dst,dict(status="BLOCKED",reason=repr(exc),gpu_h=0))
        return False
    if card["used_mib"]>64 or card["utilization"]!=0 or pre:
        save(dst,dict(status="BLOCKED",reason="ORIGINAL_GPU_NOT_IDLE",gpu_h=0,card=card,pre=pre))
        return False
    start=time.monotonic()
    begin=datetime.now(timezone.utc).isoformat()
    command=[sys.executable,"-B","-u","src/generate113.py","test","resume"]
    why=None
    with (L/"test_continuation_gpu.log").open("x") as log, (L/"test_continuation_guard.log").open("x",buffering=1) as events:
        child=subprocess.Popen(command,env=os.environ|{"P113_UUID":u,"CUDA_VISIBLE_DEVICES":u},
                               cwd=H,start_new_session=True,stdout=log,stderr=subprocess.STDOUT)
        try:
            while child.poll() is None:
                if time.monotonic()-start>=seconds-16:
                    why="BUDGET"
                    break
                guarded_poll(child,u,start+seconds,events)
                time.sleep(3)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            why=repr(exc)
        finally:
            if child.poll() is None:
                terminate(child)
        try:
            after=read_apps(u)
            free=not any(a["pid"]==child.pid for a in after)
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            after=[]
            free=False
            why=(why or "")+repr(exc)
    dt=time.monotonic()-start
    ok=why is None and child.returncode==0 and dt<=seconds and free
    save(dst,dict(status="PASS" if ok else "STOP", returncode=child.returncode,reason=why,
         seconds=dt,gpu_h=dt/3600,card=card,pre=pre,after=after,device_released=free,
         begin=begin,end=datetime.now(timezone.utc).isoformat(),command=command[3:],cap_seconds=seconds))
    return ok


if __name__=="__main__":
    raise SystemExit(not main())
