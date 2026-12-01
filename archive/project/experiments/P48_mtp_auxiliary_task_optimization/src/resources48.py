"""Single authorized H20, current peer IDs, and a monotonic holding deadline."""
import os
import socket
import time

from gpu_compute-2_resume47 import snapshot, start_ticks
from study48 import DATA, data


def guard(empty=False):
    approval = data(DATA / "gpu_authorization.json")
    assert socket.gethostname() == approval["host"]
    assert os.environ["CUDA_VISIBLE_DEVICES"] == approval["uuid"]
    if time.monotonic() >= float(os.environ["P48_GPU_DEADLINE"]):
        raise TimeoutError("P48 GPU holding budget exhausted")
    current = snapshot()
    assert (current["index"], current["uuid"], current["name"]) == (approval["index"], approval["uuid"], "NVIDIA H20")
    unknown = [p for p in current["processes"] if (empty or p["pid"] != os.getpid())
               and approval["peers"].get(str(p["pid"]), -1) != start_ticks(p["pid"])]
    if unknown or current["free_mib"] < 12288 or (empty and not current["processes"] and current["used_mib"] > 1):
        raise RuntimeError(f"P48 GPU resource conflict {current}")
    return current


def device():
    import torch
    guard(empty=True)
    assert torch.cuda.device_count() == 1
    prop = torch.cuda.get_device_properties(0)
    assert str(prop.uuid).removeprefix("GPU-") == os.environ["CUDA_VISIBLE_DEVICES"].removeprefix("GPU-")
    assert prop.name == "NVIDIA H20"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch.device("cuda:0")


def sync():
    import torch
    torch.cuda.synchronize()
    return time.monotonic()
