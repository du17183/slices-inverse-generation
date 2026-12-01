"""Bind the experiment to an approved physical H20 UUID and preserve peer ownership."""
import os
import socket
import time

from gpu44 import snapshot
from gpu_compute-2_resume47 import start_ticks
from study49 import DATA, data


def guard(empty=False):
    if time.monotonic()>=float(os.environ["P49_GPU_DEADLINE"]):
        raise TimeoutError("P49 measured GPU deadline")
    record=data(DATA/"gpu_authorization.json")
    assert socket.gethostname()==record["host"] and os.environ["CUDA_VISIBLE_DEVICES"]==record["uuid"]
    s=snapshot()
    current=next(r for r in s["cards"] if r["uuid"]==record["uuid"])
    assert current["index"]==record["index"] and current["name"]=="NVIDIA H20"
    active=[r for r in s["processes"] if r["uuid"]==current["uuid"]]
    unexpected=[r for r in active if (empty or r["pid"]!=os.getpid()) and
                record["peers"].get(str(r["pid"]),-1)!=start_ticks(r["pid"])]
    if unexpected or current["used_mib"]>80000 or (empty and not active and current["used_mib"]>1):
        raise RuntimeError(f"P49 GPU resource gate: {current}, {unexpected}")
    return dict(**current,processes=active)


def device():
    import torch
    expected=guard(empty=True)
    assert torch.cuda.device_count()==1
    props=torch.cuda.get_device_properties(0)
    assert str(props.uuid).removeprefix("GPU-")==expected["uuid"].removeprefix("GPU-")
    assert props.name=="NVIDIA H20"
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    return torch.device("cuda:0")


def sync():
    import torch
    torch.cuda.synchronize()
    return time.monotonic()
