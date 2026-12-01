"""Reserve actual P86 GPU time with a process-wide hard cap and per-device guards."""
import argparse
from contextlib import contextmanager
import fcntl
import os
import signal
import socket
import subprocess
import sys
import time
from uuid import uuid4

from common88 import AUTH,ROOT as OUT,read,dump

LEDGER=OUT/"logs/gpu_budget.json"

@contextmanager
def locked():
    with (OUT/"logs/gpu_budget.lock").open("a") as h:
        fcntl.flock(h,fcntl.LOCK_EX)
        values=read(LEDGER) if LEDGER.exists() else []
        yield values
        dump(LEDGER,values)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("card",type=int,choices=tuple(map(int,AUTH["cards"])))
    p.add_argument("cap",type=int)
    p.add_argument("program",choices=("train","generate","calibration"))
    p.add_argument("args",nargs=argparse.REMAINDER)
    a=p.parse_args()
    uid=AUTH["cards"][str(a.card)]
    assert socket.gethostname()==AUTH["host"] and a.cap>=20
    res=subprocess.check_output(["nvidia-smi","-i",str(a.card),"--query-gpu=uuid,name,memory.free,utilization.gpu,compute_mode",
          "--format=csv,noheader,nounits"],text=True,timeout=8).strip()
    phys,name,free,util,mode=map(str.strip,res.split(","))
    assert phys==uid and "H20" in name and int(free)>=18432 and mode=="Default",res
    apps=subprocess.check_output(["nvidia-smi","-i",str(a.card),"--query-compute-apps=gpu_uuid,pid,used_memory",
               "--format=csv,noheader,nounits"],text=True,timeout=8).strip()
    print("RESOURCE",a.card,res,apps,flush=True)
    ident=uuid4().hex
    with locked() as values:
        assert not any(v["status"] is None and v["card"]==a.card for v in values)
        committed=sum(v["wall_s"] if v["status"] is not None else v["reserved_s"] for v in values)
        if committed+a.cap>AUTH["max_gpu_seconds"]:
            raise TimeoutError(f"Budget {committed+a.cap} seconds including reservation")
        start=time.time()
        values.append(dict(id=ident,card=a.card,uuid=uid,host=socket.gethostname(),wall_start=start,owner_pid=os.getpid(),
           status=None,reserved_s=a.cap,work=[a.program,*a.args],preflight_utilization_percent=int(util),preflight_processes=apps))

    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop)
    status=1
    child=None
    try:
        child=subprocess.Popen([sys.executable,"-u",str(OUT/"src"/"worker88.py"),a.program,*a.args],
                    env=os.environ|{"CUDA_VISIBLE_DEVICES":uid,"P86_CARD":str(a.card),
                                    "P76X_DEADLINE_EPOCH":str(start+a.cap-8),"P88_LEASE_START_EPOCH":str(start)})
        status=child.wait(timeout=a.cap-3)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()
        status=124
    except KeyboardInterrupt:
        if child is not None and child.poll() is None:
            child.kill()
            child.wait()
        status=130
    finally:
        with locked() as values:
            q=next(v for v in values if v["id"]==ident)
            end=time.time()
            q.update(status=status,wall_end=end,wall_s=end-start)
    raise SystemExit(status)

if __name__=="__main__":
    main()
