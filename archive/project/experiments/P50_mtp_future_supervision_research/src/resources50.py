"""Shared H20 guard. Only our subprocess group can be stopped."""
import os
import socket
import subprocess
import time

from gpu44 import query
from study50 import DATA, data


def snapshot():
    rows = query(("index","uuid","name","memory.total","memory.used","memory.free","utilization.gpu"),"gpu")
    cards = [dict(index=int(i),uuid=u,name=n,total=int(t),used=int(m),free=int(f),util=int(v))
             for i,u,n,t,m,f,v in rows if int(i) in (0,5)]
    p = query(("gpu_uuid","pid","used_memory"), "compute-apps")
    active = [dict(uuid=u,pid=int(i),mib=int(m)) for u,i,m in p if u in {c["uuid"] for c in cards}]
    return dict(time=time.time(),host=socket.gethostname(),cards=cards,processes=active)


def guard(empty=False):
    if time.monotonic() >= float(os.environ["P50_DEADLINE"]):
        raise TimeoutError("P50 stage GPU deadline")
    record = data(DATA / "gpu_authorization.json")
    assert socket.gethostname()==record["host"] and os.environ["CUDA_VISIBLE_DEVICES"]==record["uuid"]
    snap=snapshot()
    current=next(x for x in snap["cards"] if x["uuid"]==record["uuid"])
    assert current["index"]==record["index"]==0 and current["name"]=="NVIDIA H20"
    people=[p for p in snap["processes"] if p["uuid"]==record["uuid"] and p["pid"]!=os.getpid()]
    if current["free"] < (record["min_prelaunch_mib"] if empty else record["min_operating_mib"]):
        raise RuntimeError(f"P50 shared memory pressure {current}, {people}")
    if empty and sum(p["mib"] for p in people)>record["pause_peer_mib"]:
        raise RuntimeError(f"P50 pauses new launches due to shared pressure {current}, {people}")
    return dict(**current,peers=people)


def device():
    import torch
    expected=guard(empty=True)
    assert torch.cuda.device_count()==1
    props=torch.cuda.get_device_properties(0)
    assert str(props.uuid).removeprefix("GPU-")==expected["uuid"].removeprefix("GPU-")
    assert props.name=="NVIDIA H20"
    torch.cuda.set_per_process_memory_fraction(.35, 0)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    return torch.device("cuda:0")


def sync():
    import torch
    torch.cuda.synchronize()
    return time.monotonic()
