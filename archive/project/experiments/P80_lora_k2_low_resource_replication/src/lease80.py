"""Single physical card budget and child lifetime."""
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

from common80 import OUT, GPU, read, dump

LEDGER=OUT/"logs/gpu_budget.json"


@contextmanager
def locked():
    with (OUT/"logs/gpu_budget.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        rows=read(LEDGER) if LEDGER.exists() else []
        yield rows
        dump(LEDGER,rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("cap",type=int)
    parser.add_argument("program",choices=("train80.py","inference80.py"))
    parser.add_argument("args",nargs=argparse.REMAINDER)
    a=parser.parse_args()
    assert socket.gethostname()=="compute-2" and os.environ["CUDA_VISIBLE_DEVICES"]==GPU
    assert 20<=a.cap<=14400
    limit=read(OUT/"configs/settings.json")["total_gpu_s"]
    with locked() as rows:
        if any(r["status"] is None for r in rows):
            raise RuntimeError("A P80 lease already holds GPU0")
        spent=sum(r["wall_s"] for r in rows)
        if spent+a.cap>limit:
            raise TimeoutError(f"Lease {a.cap}s exceeds remaining {limit-spent:.1f}s")
        key=uuid4().hex
        start=time.time()
        rows.append(dict(id=key,card=0,uuid=GPU,host=socket.gethostname(),wall_start=start,
                         status=None,reserved_s=a.cap,work=[a.program,*a.args]))
    def stop(signum,frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop)
    code=1
    try:
        code=subprocess.run([sys.executable,"-u",str(OUT/"src"/a.program),*a.args],
             timeout=a.cap-3,env=os.environ|{"P76X_DEADLINE_EPOCH":str(start+a.cap-8)}).returncode
    except subprocess.TimeoutExpired:
        code=124
    except KeyboardInterrupt:
        code=130
    finally:
        with locked() as rows:
            q=next(r for r in rows if r["id"]==key)
            now=time.time()
            q.update(status=code,wall_end=now,wall_s=now-start)
    raise SystemExit(code)


if __name__=="__main__":
    main()
