"""Track single-card wall time across separately run, resumable P76-X stages."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from uuid import uuid4

out=Path(__file__).resolve().parents[1]
actions=out/"logs/gpu_budget.jsonl"
gpu_ids={"GPU-REDACTED":0,"GPU-REDACTED":1,
         "GPU-REDACTED":2,"GPU-REDACTED":3}
cap=14400.


def append(record):
    with actions.open("a",buffering=1) as stream:
        stream.write(json.dumps(record)+"\n")


def main():
    assert socket.gethostname()=="compute-1"
    uuid=os.environ["CUDA_VISIBLE_DEVICES"]
    assert uuid in gpu_ids
    old=[json.loads(l) for l in actions.read_text().splitlines()] if actions.exists() else []
    ended={q["id"] for q in old if q["event"]=="end"}
    if any(q["id"] not in ended for q in old if q["event"]=="start"):
        raise RuntimeError("An earlier GPU interval is still open")
    consumed=sum(q["wall_s"] for q in old if q["event"]=="end")
    allowance=cap-consumed-8.
    if allowance<=0:
        raise TimeoutError("GPU budget exhausted")
    uid=str(uuid4())
    job=sys.argv[1:]
    start=time.time()
    append(dict(event="start",id=uid,wall_start=start,physical_gpu=gpu_ids[uuid],uuid=uuid,cmd=job))
    status=1
    try:
        env=os.environ|{"P76X_DEADLINE_EPOCH":str(start+allowance)}
        status=subprocess.run(job,timeout=allowance,env=env).returncode
    except subprocess.TimeoutExpired:
        status=124
    finally:
        append(dict(event="end",id=uid,wall_end=time.time(),wall_s=time.time()-start,
                    physical_gpu=gpu_ids[uuid],uuid=uuid,status=status))
    return status


if __name__=="__main__":
    raise SystemExit(main())
