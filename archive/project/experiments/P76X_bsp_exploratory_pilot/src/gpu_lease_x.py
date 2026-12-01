"""Per-device wall accounting under a preallocated total P76-X budget."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]
GPU_GROUP={
    "local":{"host":"compute-1","card":2,"uuid":"GPU-REDACTED"},
    "remote5":{"host":"compute-2","card":5,"uuid":"GPU-REDACTED"},
    "remote6":{"host":"compute-2","card":6,"uuid":"GPU-REDACTED"},
}

def journal(which):
    return ROOT/"logs"/f"gpu_lease_{which}.jsonl"


def records(path):
    return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []


def write_to(path,row):
    with path.open("a",buffering=1) as handle:
        handle.write(json.dumps(row)+"\n")


def used(items):
    return sum(r["wall_s"] for r in items if r["event"]=="end")


def closed(items):
    return {r["id"] for r in items if r["event"]=="start"}=={r["id"] for r in items if r["event"]=="end"}


def main():
    mode,group,*args=sys.argv[1:]
    identity=GPU_GROUP[group]
    assert socket.gethostname()==identity["host"]
    assert os.environ["CUDA_VISIBLE_DEVICES"]==identity["uuid"]
    split=ROOT/"configs"/"parallel_leases.json"
    rules=json.loads(split.read_text())
    past=records(ROOT/"logs/gpu_budget.jsonl")
    assert closed(past)
    previous={g:records(journal(g)) for g in GPU_GROUP}
    if mode=="train":
        limits=rules["train_caps_s"]
        assert args==[rules["arms"][group]] and closed(previous[group])
        assert used(past)+sum(limits.values())<14400
        seconds=limits[group]-used(previous[group])-10
        child=[sys.executable,"-u",str(ROOT/"src/dispatch_trainx.py"),*args]
    elif mode=="followup":
        assert group=="local" and all(closed(p) for p in previous.values())
        assert all((ROOT/"training"/arm/"done.json").exists() for arm in ("A1","A2","A3","A4"))
        args=tuple(args)
        allowed={("generate",):("genx.py","generate"),
                 ("mechanism",):("conditionx.py","evaluate")}
        source,command=allowed[args]
        seconds=14400-used(past)-sum(used(p) for p in previous.values())-10
        child=[sys.executable,"-u",str(ROOT/"src"/source),command]
    else:
        raise ValueError(mode)
    if seconds<=0:
        raise TimeoutError("No remaining GPU lease")
    uid=str(uuid4())
    start=time.time()
    f=journal(group)
    write_to(f,dict(event="start",id=uid,activity=mode,cmd=child,max_s=seconds,wall_start=start,**identity))
    code=1
    try:
        code=subprocess.run(child,env=os.environ|{"P76X_DEADLINE_EPOCH":str(start+seconds)},timeout=seconds).returncode
    except subprocess.TimeoutExpired:
        code=124
    finally:
        write_to(f,dict(event="end",id=uid,status=code,activity=mode,cmd=child,
            wall_s=time.time()-start,wall_end=time.time(),**identity))
    return code


if __name__=="__main__":
    raise SystemExit(main())
