"""Select one idle H20, enforce a total cap and retain only this job's lease evidence."""
from datetime import datetime,timezone
import os,socket,subprocess,sys,time
from b2_guard import apps,query,terminate
from io110 import *

def main(stage):
    assert socket.gethostname().split(".")[0]=="compute-2"
    lock=read(M/"plan.json")
    assert lock["protocol_sha256"]==protocol()
    prior=0 if stage=="pilot" else read(M/"pilot_gpu.json")["seconds"]
    if stage=="test":assert read(M/"pilot_gate.json")["formal_go"]
    ceiling=min(480 if stage=="pilot" else lock["gpu_total_cap_s"]-prior,lock["gpu_total_cap_s"]-prior)
    peers=apps()
    c=[i for i in query() if i["used_mib"]<=64 and "H20" in i["name"] and not i["utilization"] and
       not any(x["uuid"]==i["uuid"] for x in peers)]
    path=M/f"{stage}_gpu.json"
    assert not path.exists()
    if not c:
        save(path,dict(status="BLOCKED",reason="no idle H20",seconds=0,apps=peers))
        return False
    card=min(c,key=lambda r:(r["used_mib"],r["index"]))
    start=time.monotonic()
    utc=lambda:datetime.now(timezone.utc).isoformat()
    begin=utc()
    env=os.environ|dict(CUDA_VISIBLE_DEVICES=card["uuid"],P110_LEASE_UUID=card["uuid"])
    reason=None
    with (H/"logs"/f"{stage}_gpu.log").open("x") as log:
        p=subprocess.Popen([sys.executable,"-u",str(H/"src/completion.py"),stage],env=env,stdout=log,stderr=subprocess.STDOUT,
                           start_new_session=True,cwd=H)
        try:
            while p.poll() is None:
                if time.monotonic()-start>ceiling-9:
                    reason="budget_cap";break
                if any(x["uuid"]==card["uuid"] and x["pid"]!=p.pid for x in apps()):
                    reason="external_resource_conflict";break
                time.sleep(3.)
        except (subprocess.SubprocessError,ValueError) as err:
            reason=repr(err)
        finally:
            terminate(p)
    after=apps()
    released=not any(x["uuid"]==card["uuid"] and x["pid"]==p.pid for x in after)
    seconds=time.monotonic()-start
    ok=p.returncode==0 and reason is None and released and seconds<=ceiling
    save(path,dict(status="PASS" if ok else "STOP",reason=reason,ret=p.returncode,released=released,
                  seconds=seconds,gpu_h=seconds/3600,total_seconds=prior+seconds,stage_limit_s=ceiling,card=card,start=begin,end=utc(),
                  preflight_apps=peers,ending_apps=after))
    return ok
if __name__=="__main__":raise SystemExit(not main(sys.argv[1]))
