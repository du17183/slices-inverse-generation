"""Resource monitor for the P109-independent, single-card benchmark."""
import csv
import os
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime,timezone
from p109io import *

def command(args):
    return subprocess.run(args,capture_output=True,check=True,text=True,timeout=5).stdout

def query():
    out=command(["nvidia-smi","--query-gpu=index,uuid,name,memory.used,memory.free,utilization.gpu","--format=csv,noheader,nounits"])
    return [dict(index=int(a),uuid=b,name=c,used_mib=int(d),free_mib=int(e),utilization=int(f))
            for a,b,c,d,e,f in csv.reader(out.splitlines(),skipinitialspace=True)]

def apps():
    out=command(["nvidia-smi","--query-compute-apps=gpu_uuid,pid,used_memory","--format=csv,noheader,nounits"])
    return [dict(uuid=a,pid=int(b),mib=int(c)) for a,b,c in csv.reader(out.splitlines(),skipinitialspace=True)]

def utc():
    return datetime.now(timezone.utc).isoformat()

def terminate(p):
    if p.poll() is not None:return
    os.killpg(p.pid,signal.SIGTERM)
    try:p.wait(timeout=3)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid,signal.SIGKILL)
        p.wait(timeout=3)

def main():
    assert socket.gethostname().split(".")[0]=="compute-2"
    assert not (B/"gpu_lease.json").exists()
    lock=read(M/"b2_execution_lock.json")
    assert check_protocol()==lock["protocol_sha256"]
    assert lock["hard_cap_s"]==1080
    gpu,rs=query(),apps()
    possible=[x for x in gpu if "H20" in x["name"] and x["utilization"]==0 and x["used_mib"]<=64 and
              not any(a["uuid"]==x["uuid"] for a in rs)]
    if not possible:
        save(B/"preflight.json",dict(status="BLOCKED_NO_IDLE_DEVICE",utc=utc(),gpus=gpu,compute_apps=rs))
        return False
    card=min(possible,key=lambda x:(x["used_mib"],x["index"]))
    save(B/"preflight.json",dict(status="PASS",utc=utc(),selected=card,gpus=gpu,compute_apps=rs))
    start=time.monotonic()
    t0=utc()
    why=None
    final_apps=[]
    with (L/"b2_cuda.log").open("x") as log, (B/"telemetry.jsonl").open("x",buffering=1) as telemetry:
        env=os.environ|dict(CUDA_VISIBLE_DEVICES=card["uuid"],P109_LEASE_UUID=card["uuid"])
        p=subprocess.Popen([sys.executable,"-u",str(HERE/"src/b2_acceptance.py")],
              env=env,stdout=log,stderr=subprocess.STDOUT,cwd=HERE,start_new_session=True)
        try:
            last=start-15
            while p.poll() is None:
                now=time.monotonic()
                if now-start>=lock["hard_cap_s"]-9:
                    why="GPU_HARD_LIMIT"
                    break
                if now-last>8:
                    a=[r for r in apps() if r["uuid"]==card["uuid"]]
                    c=next(g for g in query() if g["uuid"]==card["uuid"])
                    telemetry.write(json.dumps(dict(utc=utc(),elapsed_s=now-start,gpu=c,compute_apps=a))+"\n")
                    if any(r["pid"]!=p.pid for r in a):
                        why="NEW_EXTERNAL_GPU_PROCESS"
                        break
                    last=now
                time.sleep(.2)
        except BaseException as e:
            why=repr(e)
        finally:
            terminate(p)
            try:
                final_apps=apps()
                released=not any(r["uuid"]==card["uuid"] and r["pid"]==p.pid for r in final_apps)
            except (ValueError,subprocess.SubprocessError) as e:
                released=False
                why=why or repr(e)
    total=time.monotonic()-start
    status=p.returncode==0 and why is None and released and total<=lock["hard_cap_s"]
    save(B/"gpu_lease.json",dict(status="PASS" if status else "STOP",reason=why,child_exit=p.returncode,release_pass=released,
         compute_apps_at_exit=final_apps,physical_gpu=card["index"],uuid=card["uuid"],host=socket.gethostname(),
         utc_start=t0,utc_end=utc(),gpu_seconds=total,gpu_h=total/3600,hard_cap_s=lock["hard_cap_s"]))
    return status

if __name__=="__main__":raise SystemExit(not main())
