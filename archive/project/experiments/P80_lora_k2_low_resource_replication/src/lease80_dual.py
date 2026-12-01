"""Concurrent, per-device lease with the single aggregate P80 limit."""
import argparse
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from uuid import uuid4

from common80 import OUT,GPU,read,dump
from lease80 import locked,LEDGER

DEVICE6="GPU-REDACTED"
CARDS={0:GPU,6:DEVICE6}
calibration=OUT/"logs/gpu6_calibration_lease.json"


def main():
    p=argparse.ArgumentParser()
    p.add_argument("card",type=int,choices=CARDS)
    p.add_argument("cap",type=int)
    p.add_argument("args",nargs=argparse.REMAINDER)
    a=p.parse_args()
    assert socket.gethostname()=="compute-2" and os.environ["CUDA_VISIBLE_DEVICES"]==CARDS[a.card]
    limit=read(OUT/"configs/settings.json")["total_gpu_s"]
    early=a.card==6 and a.args[0]=="timing"
    assert not early or a.cap<=180
    assert a.cap>=20
    lock=read(OUT/"configs/compute_lock.json")
    key=uuid4().hex
    with locked() as ledger:
        if early:
            assert not calibration.exists()
            # Reserve all training upper bounds against the independent, short calibration.
            assert sum(lock["train_caps_by_kind"].values())*3+a.cap+230<limit
        else:
            prior=read(calibration)
            assert prior["status"]==0
            if not any(x["id"]==prior["id"] for x in ledger):
                ledger.append(prior)
            assert not any(x["card"]==a.card and x["status"] is None for x in ledger)
            used=sum(x["reserved_s"] if x["status"] is None else x["wall_s"] for x in ledger)
            assert used+a.cap<=limit
        start=time.time()
        r=dict(id=key,card=a.card,uuid=CARDS[a.card],host=socket.gethostname(),wall_start=start,
              status=None,reserved_s=a.cap,work=["dual80.py",*a.args])
        if early:
            dump(calibration,r)
        else:
            ledger.append(r)
    def stop(signum,frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop)
    status=1
    try:
        status=subprocess.run([sys.executable,"-u",str(OUT/"src/dual80.py"),*a.args],
            timeout=a.cap-3,env=os.environ|{"P76X_DEADLINE_EPOCH":str(start+a.cap-8)}).returncode
    except subprocess.TimeoutExpired:
        status=124
    except KeyboardInterrupt:
        status=130
    finally:
        with locked() as ledger:
            now=time.time()
            r.update(status=status,wall_end=now,wall_s=now-start)
            if early:
                dump(calibration,r)
            else:
                q=next(x for x in ledger if x["id"]==key)
                q.update(r)
    raise SystemExit(status)


if __name__=="__main__":
    main()
