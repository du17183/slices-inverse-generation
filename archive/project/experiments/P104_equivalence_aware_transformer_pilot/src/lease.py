"""Stage watchdog, card isolation, conservative held-wall accounting."""
import argparse
import json
import os
import signal
import subprocess
import sys
import time

from common104 import *

def current(card):
    inv=subprocess.check_output(["nvidia-smi","-i",card,"--query-gpu=uuid,name,memory.free","--format=csv,noheader,nounits"],text=True).strip()
    apps=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid,used_gpu_memory","--format=csv,noheader,nounits"],text=True)
    uid, name, free = (p.strip() for p in inv.split(","))
    return dict(uuid=uid,name=name,free_MiB=int(free),apps=[line for line in apps.splitlines() if line.startswith(uid+",")])

def run(stage, card, limit, commands):
    import socket
    assert socket.gethostname().split(".")[0]=="compute-2"
    assert card in ("0","6") and stage in ("smoke","train","sample")
    uuid=load(M/"GPU_preflight.json")["cards"][card]["uuid"]
    a=M/f"lease_{stage}_{card}.json"
    if a.exists():
        raise RuntimeError("existing lease: preserve its accounting; see committed checkpoint/block resume")
    before=current(card)
    assert before["uuid"]==uuid and before["free_MiB"]>=18000,before
    start=time.monotonic()
    started=time.time()
    env=os.environ|{"CUDA_VISIBLE_DEVICES":uuid, "CUDA_DEVICE_ORDER":"PCI_BUS_ID"}
    children=[]
    state=dict(stage=stage,card=card,uuid=uuid,start_epoch=started,before=before,limit_s=limit,status="RUNNING",children=children)
    save(a,state)
    p=None
    returncode=0
    try:
        for args in commands:
            if time.monotonic()>=start+limit: 
                returncode=124
                break
            key="_".join(map(str,args)).replace("/","_")
            with (H/"logs"/f"{stage}_{card}_{key}.log").open("a") as f:
                p=subprocess.Popen([sys.executable,*map(str,args)],cwd=H,stdout=f,stderr=f,env=env,start_new_session=True)
                children.append(dict(pid=p.pid,args=args))
                save(a,state)
                try:
                    returncode=p.wait(timeout=max(0,start+limit-time.monotonic()))
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid,signal.SIGKILL)
                    p.wait()
                    returncode=124
                children[-1]["exit_code"]=returncode
            if returncode: break
    finally:
        observed=current(card)
        pids={str(x["pid"]) for x in children}
        def is_ours(record):
            parts=record.split(",")
            return len(parts)>1 and parts[1].strip() in pids
        for _ in range(5):
            if not any(is_ours(row) for row in observed["apps"]): break
            time.sleep(.2)
            observed=current(card)
        release=not any(is_ours(row) for row in observed["apps"])
        state.update(status="PASS" if returncode==0 and release else "STOP",code=returncode,
                     after=observed,contexts_released=release,seconds=time.monotonic()-start)
        save(a,state)
    return 0 if state["status"]=="PASS" else returncode or 1

if __name__=="__main__":
    stage,card=sys.argv[1:3]
    if stage=="smoke":
        assert card=="0"
        limit=350
        commands=[["src/reva_training.py",card,10401,a,"--smoke"] for a in ("MLE","REVA")]
    elif stage in ("train","sample"):
        assert load(M/"P104_phase_resource_plan.json")["decision"]=="PASS"
        limit=2325 if stage=="train" else 705
        if stage=="train":
            todo={"0":[(10401,"MLE"),(10401,"REVA"),(10403,"MLE"),(10403,"REVA")],
                  "6":[(10402,"MLE"),(10402,"REVA")]}[card]
            commands=[["src/reva_training.py",card,s,a] for s,a in todo]
        else:
            commands=[["src/generate104.py",card]]
    else:
        raise ValueError(stage)
    sys.exit(run(stage,card,limit,commands))
