"""Acquire only an idle H20 and meter the new C0 work."""
from datetime import datetime,timezone
import os
import socket
import subprocess
import sys
import time

from b2_guard import apps,query,terminate
from guard_continuation113 import read_apps, guarded_poll

from core115 import *


def main(stage):
    host=socket.gethostname().split(".")[0]
    assert stage in ("pilot","test") and host in ("compute-1","compute-2")
    checklist(M/"prereg.sha256")
    checklist(M/"resource_addendum.sha256")
    assert read(M/"cpu_gate.json")["status"]=="PASS"
    lock=read(M/"experiment_lock.json")
    cap=lock["new_gpu_caps"]["pilot_seconds"]
    if stage=="test":
        assert read(M/"pilot_gate.json")["status"]=="PASS"
        assert read(M/"pilot_cross_host_parity.json")["status"]=="PASS"
        cap=lock["new_gpu_caps"]["total_seconds"]-read(M/"pilot_lease.json")["seconds"]
    dst=M/f"{stage}_lease.json"
    assert not dst.exists() and cap>0
    try:
        avail=query()
        all_apps=apps()
        cards=[v for v in avail if "H20" in v["name"] and v["used_mib"]<=64 and v["utilization"]==0 and
               not any(a["uuid"]==v["uuid"] for a in all_apps)]
    except (OSError,ValueError,subprocess.SubprocessError) as e:
        save(dst,dict(status="BLOCKED",reason=repr(e),gpu_h=0))
        return False
    if not cards:
        save(dst,dict(status="BLOCKED",reason="No idle H20",gpu_h=0,all_apps=all_apps))
        return False
    card=min(cards,key=lambda v:(v["used_mib"],v["index"]))
    u=card["uuid"]
    try:
        pre=read_apps(u)
    except (OSError,ValueError,subprocess.SubprocessError) as e:
        save(dst,dict(status="BLOCKED",reason=repr(e),gpu_h=0,card=card))
        return False
    if pre:
        save(dst,dict(status="BLOCKED",reason="Nonempty GPU after preflight",gpu_h=0,card=card,pre=pre))
        return False
    assert not (D/stage).exists()
    why=None
    t0=time.monotonic()
    utc=datetime.now(timezone.utc).isoformat()
    with (L/f"{stage}_gpu.log").open("x") as log,(L/f"{stage}_guard.log").open("x",buffering=1) as events:
        child=subprocess.Popen([sys.executable,"-B","-u","src/generate115.py",stage],
            cwd=H,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
            env=os.environ|{"CUDA_VISIBLE_DEVICES":u,"P115_UUID":u,"P115_HOST":host})
        try:
            while child.poll() is None:
                if time.monotonic()-t0>=cap-16:
                    why="GPU budget"
                    break
                guarded_poll(child,u,t0+cap,events)
                time.sleep(3)
        except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as e:
            why=repr(e)
        finally:
            terminate(child)
    try:
        after=read_apps(u)
        released=not any(r["pid"]==child.pid for r in after)
    except (ValueError,OSError,subprocess.SubprocessError) as e:
        after=[]
        released=False
        why=(why or "")+repr(e)
    seconds=time.monotonic()-t0
    ok=why is None and child.returncode==0 and released and seconds<=cap
    save(dst,dict(status="PASS" if ok else "STOP",stage=stage,host=host,card=card,seconds=seconds,gpu_h=seconds/3600,
         cap_s=cap,reason=why,returncode=child.returncode,device_released=released,pre=pre,all_preflight_apps=all_apps,
         after=after,begin=utc,end=datetime.now(timezone.utc).isoformat()))
    print(stage,"lease",ok,seconds,card,flush=True)
    return ok


if __name__=="__main__":
    raise SystemExit(not main(sys.argv[1]))
