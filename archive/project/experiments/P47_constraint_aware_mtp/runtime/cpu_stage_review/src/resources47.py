"""P47 execution guard, isolated from historical P46 state."""
import os
import time
from gpu44 import snapshot
from study47 import PLAN


def guard(empty=False):
    cutoff=float(os.environ["P47_GPU_STOP_EPOCH"])
    if time.time()>=cutoff:
        raise TimeoutError("P47 cumulative holding limit")
    target=os.environ["CUDA_VISIBLE_DEVICES"]
    snap=snapshot()
    gpu=next(r for r in snap["cards"] if r["uuid"]==target)
    other=[r for r in snap["processes"] if r["uuid"]==target and (empty or r["pid"]!=os.getpid())]
    if gpu["name"]!="NVIDIA H20" or other or (empty and gpu["used_mib"]>1):
        raise RuntimeError(f"Exclusive H20 conflict {gpu} {other}")
    return gpu


def device():
    import torch
    if os.environ.get("P47_CPU_REFERENCE")=="1":
        assert os.environ["CUDA_VISIBLE_DEVICES"]==""
        torch.set_num_threads(16)
        return torch.device("cpu")
    guard(empty=True)
    assert torch.cuda.device_count()==1
    props=torch.cuda.get_device_properties(0)
    assert str(props.uuid).removeprefix("GPU-")==os.environ["CUDA_VISIBLE_DEVICES"].removeprefix("GPU-")
    assert props.name=="NVIDIA H20"
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    return torch.device("cuda:0")


def sync(d):
    if d.type=="cuda":
        import torch
        torch.cuda.synchronize()
    return time.monotonic()
