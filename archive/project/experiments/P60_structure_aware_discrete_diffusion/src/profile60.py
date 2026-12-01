"""Profile existing tokens on the assigned card, without proposing candidates."""
import json
import os
import time

import torch

from common60 import EXP, HERE, dump, load, require_gpu, sha
from data60 import BOS, G, PAD
from generate60 import AR_SHA
from train60 import config_model, set_watchdog


def profile(label,forward,n):
    torch.cuda.synchronize()
    begun=time.monotonic()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
        record_shapes=False,profile_memory=False,
    ) as capture:
        forward()
        torch.cuda.synchronize()
    wall=time.monotonic()-begun
    file=HERE/".runtime"/f"{label}_kineto.json"
    capture.export_chrome_trace(str(file))
    rows=json.loads(file.read_text())["traceEvents"]
    segments=sorted((x["ts"],x["ts"]+x["dur"]) for x in rows
                    if x.get("cat")=="kernel" and x.get("ph")=="X")
    if not segments:
        raise RuntimeError(f"No CUDA kernel activities for {label}")
    active=0
    stop=float("-inf")
    for lo,hi in segments:
        active+=max(0,hi-max(lo,stop))
        stop=max(stop,hi)
    return dict(label=label,forwards=n,kernel_count=len(segments),kernel_union_s=active/1e6,
        kernel_summed_s=sum(hi-lo for lo,hi in segments)/1e6,profile_wall_s=wall,
        kernel_scope="only profiled P60 CUDA kernels, explicit forward replay")


@torch.inference_mode()
def run():
    require_gpu()
    set_watchdog()
    import sample30
    from arch46 import Replica
    from model27 import read_weight
    from kv import KVDecoder
    row=load("generation/main/block_000.json")["B0"][0]
    mdinfo=load("metrics/best_conditioned.json")
    path=HERE/"checkpoints"/mdinfo["path"]
    assert sha(path)==mdinfo["sha256"]
    d=config_model(torch.device("cuda:0")).eval()
    d.load_state_dict(torch.load(path,weights_only=True,map_location="cuda:0"),strict=True)
    ar=Replica("M3",42).eval().cuda()
    w=EXP/"P46_mtp_k2_replication/runs/seed_42/M3/step_2000/model.pt"
    assert sha(w)==AR_SHA
    ar.load_state_dict(read_weight(w),strict=True)
    started=time.monotonic()
    with ar.deployment() as base:
        _,p,s=sample30.p16.p15.inputs(row,G)
        x=torch.tensor([[BOS,*r["token_ids"][:96]] for r in row],device=p.device)
        def step():
            cache=KVDecoder(base)
            for i in range(64):
                cache(x[:,:i+1],p,s)
        step()
        a=profile("ar_cached_64",step,64)
    from generate60 import read_seq
    seq=[read_seq(r) for r in row]
    n=max(map(len,seq))
    x=torch.tensor([v+[PAD]*(n-len(v)) for v in seq],device="cuda")
    def diff():
        with torch.autocast("cuda",dtype=torch.bfloat16):
            for _ in range(16):
                d(x,torch.zeros(len(x),device=x.device))
    diff()
    b=profile("mdlm_16",diff,16)
    dump("metrics/gpu_active_profile.json",dict(probes=[a,b],gpu=os.environ["CUDA_VISIBLE_DEVICES"],pid=os.getpid(),
         elapsed_s=time.monotonic()-started,width=n,batch=len(row),no_new_generation=True))


if __name__=="__main__":
    run()
