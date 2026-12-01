"""Change the allocator ceiling for a documented OOM. Execute the frozen trainer."""
import os
import sys

import torch
import trainx
import train86

GIB=2**30

def recovery_allowance(free):
    return min(32*GIB,free-32*GIB)

def bind():
    assert torch.cuda.device_count()==1
    device=torch.cuda.get_device_properties(0)
    assert "H20" in device.name and str(device.uuid).removeprefix("GPU-")==os.environ["CUDA_VISIBLE_DEVICES"].removeprefix("GPU-")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    free,total=torch.cuda.mem_get_info()
    limit=recovery_allowance(free)
    if limit<17*GIB:
        raise RuntimeError("Insufficient free memory for the 16 GiB OOM recovery with 32 GiB headroom")
    torch.cuda.set_per_process_memory_fraction(limit/total)
    trainx.line(trainx.OUT/"logs/gpu_observations.jsonl",dict(event="bind_recovery",time=train86.time.time(),
        pid=os.getpid(),uuid=str(device.uuid),free_bytes=free,total_bytes=total,allocator_limit=limit))

def main():
    stage,arm=sys.argv[1:]
    assert stage in ("benchmark","train")
    assert train86.AUTH["training_cards"][arm]==int(os.environ["P86_CARD"])
    trainx.bind=bind
    if stage=="benchmark":
        train86.benchmark(int(os.environ["P86_CARD"]),[arm])
    else:
        train86.train(arm)

if __name__=="__main__":
    main()
