"""Physical GPU binding and lightweight shared-resource guard."""
import os
import socket
import subprocess
import time

from common52 import DESIGN

def query(args):
    text=subprocess.check_output(["nvidia-smi",*args,"--format=csv,noheader,nounits"],text=True,timeout=8)
    return [list(map(str.strip,l.split(","))) for l in text.strip().splitlines() if l.strip()]

def snapshot(card):
    i,uid,name,total,used,free,util=query(["-i",str(card),"--query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu"])[0]
    assert int(i)==card and uid==DESIGN["uuid"][str(card)] and name=="NVIDIA H20"
    apps=query(["-i",str(card),"--query-compute-apps=pid,used_memory"])
    return dict(time=time.time(),index=card,uuid=uid,name=name,total=int(total),used=int(used),free=int(free),util=int(util),apps=apps)

def guard(empty=False):
    card=int(os.environ["P52_CARD"])
    assert socket.gethostname()==DESIGN["host"]
    assert os.environ["CUDA_VISIBLE_DEVICES"]==DESIGN["uuid"][str(card)]
    if time.monotonic()>=float(os.environ["P52_DEADLINE"]):
        raise TimeoutError("P52 aggregate GPU budget")
    now=snapshot(card)
    threshold=DESIGN["minimum_prelaunch_free_mib" if empty else "minimum_live_free_mib"]
    if now["free"]<threshold:
        raise RuntimeError(f"P52 insufficient shared memory reserve {now}, threshold {threshold}")
    return now

def device():
    import torch
    expected=guard(empty=True)
    assert torch.cuda.device_count()==1
    prop=torch.cuda.get_device_properties(0)
    assert str(prop.uuid).removeprefix("GPU-")==expected["uuid"].removeprefix("GPU-")
    torch.cuda.set_per_process_memory_fraction((DESIGN["allocator_cap_mib"]*2**20)/prop.total_memory,0)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    return torch.device("cuda:0")
