"""Reserve one amended GPU phase against P81's unchanged cumulative time limit."""
import argparse
import os
import signal
import socket
import subprocess
import sys
import time
from uuid import uuid4

from common81 import OUT,read
from lease81 import locked

p=argparse.ArgumentParser()
p.add_argument("card",choices=("5","7"))
p.add_argument("phase",choices=("matched","response"))
p.add_argument("cap",type=int)
a=p.parse_args()
lock=read(OUT/"configs/multi_gpu_amendment.json")
r=lock["devices"][a.card]
assert r["phase"]==a.phase and socket.gethostname()==lock["host"]=="compute-2"
assert 20<=a.cap and lock["gpu_seconds_cumulative_cap"]==read(OUT/"configs/settings.json")["total_gpu_s"]
gpu=r["uuid"]
found=subprocess.check_output(["nvidia-smi","-i",a.card,"--query-gpu=uuid,name,memory.free,compute_mode",
        "--format=csv,noheader,nounits"],text=True,timeout=6)
uid,name,free,mode=map(str.strip,found.split(","))
assert gpu==uid and "H20" in name and int(free)>=18432 and mode=="Default"
print(found.strip(),flush=True)
ident=uuid4().hex
with locked() as rows:
    assert not any(q["status"] is None and q["card"]==int(a.card) for q in rows)
    assert not any(q["work"]==["inference81.py",a.phase] and q["status"] in (None,0) for q in rows)
    committed=sum(q["wall_s"] if q["status"] is not None else q["reserved_s"] for q in rows)
    if committed+a.cap>lock["gpu_seconds_cumulative_cap"]:
        raise TimeoutError(f"Cumulative reservation {committed+a.cap:.1f}s exceeds 14400s")
    start=time.time()
    rows.append(dict(id=ident,card=int(a.card),uuid=gpu,host=lock["host"],wall_start=start,
                 status=None,reserved_s=a.cap,work=["inference81.py",a.phase]))

def on_stop(*_):
    raise KeyboardInterrupt
signal.signal(signal.SIGTERM,on_stop)
status=1
try:
    status=subprocess.run([sys.executable,"-u",str(OUT/"src/inference81.py"),a.phase],
             timeout=a.cap-3,env=os.environ|{"CUDA_VISIBLE_DEVICES":gpu,"P76X_DEADLINE_EPOCH":str(start+a.cap-8)}).returncode
except subprocess.TimeoutExpired:
    status=124
except KeyboardInterrupt:
    status=130
finally:
    with locked() as end:
        q=next(x for x in end if x["id"]==ident)
        now=time.time()
        q.update(status=status,wall_end=now,wall_s=now-start)
raise SystemExit(status)
