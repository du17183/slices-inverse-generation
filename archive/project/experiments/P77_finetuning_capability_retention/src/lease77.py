"""Shared two-card GPU holding-time budget with atomic reservations."""
import argparse
import fcntl
import os
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from uuid import uuid4
from common77 import CARDS, OUT, read, dump

INDEX=OUT/"logs/gpu_budget.json"


@contextmanager
def ledger():
    with (OUT/"logs/gpu_budget.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        rows=read(INDEX) if INDEX.exists() else []
        yield rows
        dump(INDEX,rows)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("card",type=int,choices=CARDS)
    p.add_argument("cap",type=int)
    p.add_argument("program",choices=("generate77.py","probe77.py","intervene77.py"))
    p.add_argument("args",nargs=argparse.REMAINDER)
    a=p.parse_args()
    assert socket.gethostname()=="compute-2"
    assert os.environ["CUDA_VISIBLE_DEVICES"]==CARDS[a.card]
    assert 0<a.cap<=7200
    lock=read(OUT/"configs/execution_lock.json")
    uid=str(uuid4())
    with ledger() as rows:
        if any(r["status"] is None and r["card"]==a.card for r in rows):
            raise RuntimeError("Overlapping lease")
        spent=sum(r["reserved_s"] if r["status"] is None else r["wall_s"] for r in rows)
        if spent+a.cap>lock["total_gpu_s"]:
            raise RuntimeError("GPU cap would be exceeded")
        start=time.time()
        rec=dict(id=uid,card=a.card,uuid=CARDS[a.card],host=socket.gethostname(),wall_start=start,
                 status=None,reserved_s=a.cap,work=[a.program,*a.args])
        rows.append(rec)
    code=1
    try:
        code=subprocess.run([sys.executable,"-u",str(OUT/"src"/a.program),*a.args],
                            env=os.environ|{"P76X_DEADLINE_EPOCH":str(start+a.cap-5)},
                            timeout=a.cap-2).returncode
    except subprocess.TimeoutExpired:
        code=124
    finally:
        with ledger() as rows:
            r=next(r for r in rows if r["id"]==uid)
            r.update(status=code,wall_end=time.time(),wall_s=time.time()-start)
    raise SystemExit(code)


if __name__=="__main__":
    main()
