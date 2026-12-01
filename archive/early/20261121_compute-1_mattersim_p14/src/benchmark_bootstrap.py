"""Check the physical resource before importing PyG and the MatterSim batch API."""
import gc

import torch

from p13_adapter import Monitor, isolate_visibility
from structure_metrics import ROOT, load, policy, write_json


def main():
    torch.set_num_threads(1)
    plan=policy()
    if torch.cuda.is_initialized():
        raise RuntimeError("CUDA was initialized before the physical resource gate")
    write_json(ROOT/"audit/batch_gpu_preflight.json",isolate_visibility(torch,plan))
    with Monitor(plan,ROOT/"performance/batch_gpu_monitor.jsonl") as monitor:
        from benchmark_batch import bench, calculator, external
        lock=load(ROOT/"audit/model_lock.json")
        for arm in ("1m","5m"):
            c,_=calculator(arm,lock)
            external(arm,c,True,monitor)
            bench(arm,c,plan,monitor)
            del c
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        monitor.check()


if __name__=="__main__":
    main()
