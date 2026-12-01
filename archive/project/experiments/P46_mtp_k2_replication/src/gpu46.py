"""Single-card resource guard and manifest-bound controller."""
import argparse
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from gpu44 import snapshot
from study46 import DATA, HERE, PLAN, ROOT, data, dump, operations, sha


def guard(empty=False):
    elapsed = time.time() - float(os.environ["P46_GPU_START"])
    if elapsed >= PLAN["gpu_cap_s"]:
        raise TimeoutError("P46 hard single-card allocation bound")
    uid = os.environ["CUDA_VISIBLE_DEVICES"]
    state = snapshot()
    card = next(x for x in state["cards"] if x["uuid"] == uid)
    foreign = [x for x in state["processes"] if x["uuid"] == uid and
               (empty or x["pid"] != os.getpid())]
    if foreign or (empty and (card["used_mib"] > 1 or card["util_pct"])) or card["name"] != "NVIDIA H20":
        raise RuntimeError(f"P46 GPU resource conflict: {card} {foreign}")
    return card


def bind():
    import torch
    guard(empty=True)
    uid = os.environ["CUDA_VISIBLE_DEVICES"]
    assert torch.cuda.device_count() == 1
    device = torch.cuda.get_device_properties(0)
    assert str(device.uuid).removeprefix("GPU-") == uid.removeprefix("GPU-")
    assert device.name == "NVIDIA H20"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def controller(phase):
    assert socket.gethostname() == "compute-1"
    for name in ("prereg","execution",f"{phase}_entry"):
        subprocess.run(["sha256sum","--quiet","-c",f"config/{name}.sha256"],cwd=HERE,check=True)
    for path,want in data(DATA/"source_lock.json").items():
        assert sha(ROOT/path)==want,path
    assert data(DATA/"cpu_preflight.json")["status"]=="PASS"
    initial=snapshot()
    used={p["uuid"] for p in initial["processes"]}
    free=[x for x in initial["cards"] if x["name"]=="NVIDIA H20" and x["used_mib"]<=1
          and not x["util_pct"] and x["uuid"] not in used]
    debt=0.
    if phase == "train":
        order=[("train46.py",["smoke","42","M3"])]
        order += [("train46.py", ["formal",str(s),a]) for s in PLAN["seeds"] for a in ("M1","M2","M3")]
    else:
        prior=data(DATA/"gpu_train_receipt.json")
        assert prior["status"]=="PASS"
        debt=prior["total_s"]
        free=[g for g in free if g["uuid"]==prior["card"]["uuid"]]
        order=[("sample46.py",[str(i)]) for i in range(len(list(operations())))]
    if not free:
        dump(DATA/f"gpu_{phase}_no_idle.json", initial)
        raise RuntimeError("No matching exclusive H20")
    card=min(free,key=lambda x:x["index"])
    start=time.time()
    dump(DATA/f"gpu_{phase}_start.json",dict(card=card,snapshot=initial,wall_start=start,debt_s=debt))
    env={**os.environ,"CUDA_VISIBLE_DEVICES":card["uuid"],"P46_GPU_START":str(start-debt)}
    completed=[]
    status="STOP"
    try:
        for script,args in order:
            since=time.time()
            left=PLAN["gpu_cap_s"]-(since-start+debt)
            if left<=0:
                raise TimeoutError("P46 budget has run out")
            filename=HERE/"logs"/("_".join([Path(script).stem,*args])+".log")
            with filename.open("x") as log:
                subprocess.run(["timeout","--signal=TERM","--kill-after=4",str(left),
                                sys.executable,"-u",str(HERE/"src"/script),*args],env=env,cwd=HERE,
                               stdout=log,stderr=subprocess.STDOUT,check=True)
            completed.append(dict(program=script,args=args,elapsed_s=time.time()-since))
            print(completed[-1],flush=True)
        status="PASS"
    except BaseException as err:
        dump(DATA/f"gpu_{phase}_failure.json",dict(reason=repr(err),completed=completed))
        raise
    finally:
        final=snapshot()
        elapsed=time.time()-start
        own=[p for p in final["processes"] if p["uuid"]==card["uuid"]]
        dump(DATA/f"gpu_{phase}_receipt.json",dict(status=status,card=card,elapsed_s=elapsed,
             total_s=elapsed+debt,claimed_card_current_pids=own,exit_snapshot=final,completed=completed))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("train","generate"))
    controller(p.parse_args().phase)
