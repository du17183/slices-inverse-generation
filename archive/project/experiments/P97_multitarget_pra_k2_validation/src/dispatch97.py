"""Bound each authorized shared GPU lane and preserve lease evidence."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import fcntl
import socket
import subprocess
import signal
import sys
import time

from common97 import *


def probe(card):
    opts=["nvidia-smi","-i",str(card)]
    profile=subprocess.check_output([*opts,"--query-gpu=uuid,name,memory.free,compute_mode","--format=csv,noheader,nounits"],text=True,timeout=8).strip()
    jobs=subprocess.check_output([*opts,"--query-compute-apps=gpu_uuid,pid,used_memory","--format=csv,noheader,nounits"],text=True,timeout=8).strip()
    return dict(gpu=profile,compute_apps=jobs)


def lane(card,cap):
    uid=CARDS[card]
    before=probe(card)
    uuid,name,mem,mode=map(str.strip,before["gpu"].split(","))
    assert uuid==uid and "H20" in name and int(mem)>=12000 and mode=="Default"
    lock=H/"runtime"/f"gpu{card}.lock"
    with lock.open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        previous=[read(x) for x in (H/"logs").glob(f"gpu{card}_lease_*.json")]
        assert not any(x.get("status") is None for x in previous)
        allowed=max(0.,cap-sum(x["wall_s"] for x in previous))
        assert allowed>1
        number=1+len(previous)
        exec_file=H/"logs"/f"gpu{card}_lease_{number}.json"
        start=time.monotonic()
        e=dict(card=card,uuid=uid,host="compute-2",start_epoch=time.time(),reserved_s=allowed,before=before,status=None)
        dump(exec_file,e)
        job=None
        code=1
        with (H/"logs"/f"gpu{card}_generation_{number}.log").open("x") as log:
            try:
                job=subprocess.Popen([sys.executable,"-u",str(H/"src/generate97.py"),str(card)],
                    env=os.environ|{"CUDA_VISIBLE_DEVICES":uid},stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                code=job.wait(timeout=max(1,allowed-5))
            except subprocess.TimeoutExpired:
                code=124
            finally:
                if job is not None and job.poll() is None:
                    os.killpg(job.pid,signal.SIGTERM)
                    try: job.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        os.killpg(job.pid,signal.SIGKILL)
                        job.wait(timeout=1)
                duration=time.monotonic()-start
                try: after=probe(card)
                except subprocess.SubprocessError as exc: after={"query_error":repr(exc)}
                dump(exec_file,e|dict(status=code,wall_s=duration,pid=job.pid if job else None,after=after))
        print("GPU lease",card,number,code,round(duration,3),flush=True)
        return code


def main():
    assert socket.gethostname().split(".")[0]=="compute-2" and os.environ["CUDA_VISIBLE_DEVICES"]==""
    verify(M/"formal_requests.sha256")
    a=read(M/"authorization.json")
    caps={int(k):float(v) for k,v in a["lane_caps_s"].items()}
    assert set(caps)==set(CARDS) and sum(caps)<=a["max_gpu_s"]==14400
    with ThreadPoolExecutor(max_workers=2) as pool:
        codes=list(pool.map(lambda card:lane(card,caps[card]),sorted(caps)))
    dump(M/"gpu_generation_summary.json",dict(exit_codes=codes,
        held_gpu_s=sum(read(x)["wall_s"] for x in (H/"logs").glob("gpu*_lease_*.json"))))
    if any(codes):
        raise SystemExit("One or more GPU lanes did not complete")


if __name__=="__main__":
    main()
