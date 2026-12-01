"""Own and meter only one GPU task at a time."""
import os,socket,subprocess,sys,time
from datetime import datetime,timezone
from core112 import *

def main(label,seconds,command):
    from b2_guard import apps,query,terminate
    assert socket.gethostname().split(".")[0]=="compute-2"
    pre=apps()
    candidates=[x for x in query() if "H20" in x["name"] and x["used_mib"]<=64 and x["utilization"]==0 and
             not any(e["uuid"]==x["uuid"] for e in pre)]
    dst=M/f"{label}_lease.json"
    assert not dst.exists()
    if not candidates:
        save(dst,dict(status="BLOCKED",stage=label,reason="NO_EMPTY_H20",seconds=0,gpu_h=0,pre=pre))
        return False
    of=sorted(candidates,key=lambda r:(r["used_mib"],r["index"]))[0]
    starts=datetime.now(timezone.utc).isoformat()
    t=time.monotonic(); why=None
    with (L/(label+"_gpu.log")).open("x") as f:
        pr=subprocess.Popen([sys.executable,"-B","-u",*command],env=os.environ|{"CUDA_VISIBLE_DEVICES":of["uuid"],"P112_UUID":of["uuid"]},cwd=H,
             start_new_session=True,stdout=f,stderr=subprocess.STDOUT)
        try:
            while pr.poll() is None:
                if time.monotonic()-t>=seconds-8:why="budget";break
                if any(a["uuid"]==of["uuid"] and a["pid"]!=pr.pid for a in apps()):why="resource_conflict";break
                time.sleep(3)
        except (ValueError,subprocess.SubprocessError) as e:why=repr(e)
        finally:terminate(pr)
    after=apps();dt=time.monotonic()-t
    free=not any(g["pid"]==pr.pid and g["uuid"]==of["uuid"] for g in after)
    ok=why is None and pr.returncode==0 and dt<=seconds and free
    save(dst,dict(stage=label,status="PASS" if ok else "STOP",returncode=pr.returncode,reason=why,seconds=dt,gpu_h=dt/3600,card=of,
                  device_released=free,pre=pre,after=after,begin=starts,end=datetime.now(timezone.utc).isoformat(),cmd=command))
    return ok
if __name__=="__main__":raise SystemExit(not main(sys.argv[1],float(sys.argv[2]),sys.argv[3:]))
