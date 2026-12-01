import os,socket,subprocess,sys,time
from datetime import datetime,timezone
from b2_guard import apps,query,terminate
from io111 import *

def main(stage):
    assert socket.gethostname().split(".")[0]=="compute-2"
    l=read(M/"identity.json");assert protocol()==l["protocol"]
    if stage=="validation":assert read(M/"pilot_gate.json")["go"]
    if stage=="test":assert read(M/"validation_lock.json")["formal_go"]
    f=M/f"{stage}_lease.json"
    assert not f.exists()
    used=sum(read(p)["seconds"] for p in M.glob("*_lease.json"))
    cap=min(480,l["total_cap_gpu_s"]-used) if stage=="pilot" else l["total_cap_gpu_s"]-used
    aa=apps()
    opts=[r for r in query() if "H20" in r["name"] and r["used_mib"]<=64 and not r["utilization"] and
          not any(q["uuid"]==r["uuid"] for q in aa)]
    if not opts or cap<=20:
        save(f,dict(status="BLOCKED",reason="no idle or approved capacity",seconds=0,preflight=aa));return False
    card=min(opts,key=lambda r:(r["used_mib"],r["index"]))
    start=time.monotonic();t0=datetime.now(timezone.utc).isoformat()
    why=None
    with (L/f"{stage}_gpu.log").open("x") as log:
        q=subprocess.Popen([sys.executable,"-u",str(H/"src/generate111.py"),stage],cwd=H,
             env=os.environ|dict(CUDA_VISIBLE_DEVICES=card["uuid"],P111_UUID=card["uuid"]),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            while q.poll() is None:
                if time.monotonic()-start>=cap-8:why="budget";break
                if any(r["uuid"]==card["uuid"] and r["pid"]!=q.pid for r in apps()):why="resource_conflict";break
                time.sleep(3)
        except (subprocess.SubprocessError,ValueError) as err:why=repr(err)
        finally:terminate(q)
    after=apps(); released=not any(r["pid"]==q.pid and r["uuid"]==card["uuid"] for r in after)
    dt=time.monotonic()-start;ok=why is None and q.returncode==0 and released and dt<=cap
    save(f,dict(status="PASS" if ok else "STOP",reason=why,ret=q.returncode,released=released,card=card,seconds=dt,
                gpu_h=dt/3600,total_seconds=dt+used,budget=cap,utc_start=t0,utc_end=datetime.now(timezone.utc).isoformat(),
                preflight=aa,after=after))
    return ok

if __name__=="__main__":raise SystemExit(not main(sys.argv[1]))
