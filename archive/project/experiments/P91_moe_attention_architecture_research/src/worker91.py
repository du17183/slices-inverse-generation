"""Run a frozen task on a UUID-bound P91 lease."""
import sys
from pathlib import Path
import torch

from common91 import *

def main():
    job,*args=sys.argv[1:]
    bind_core()
    if job=="train":
        from train91 import run
        run(args[0])
        return
    if job=="probe":
        from profile91 import run
        run()
        return
    if job!="generate":
        raise ValueError(job)
    import generate86 as engine
    from architecture86 import build as default_build
    from models91 import build, cache_for
    import validation86
    engine.cache_for=cache_for
    validation86.cache_for=cache_for
    original=engine.model_for

    @torch.inference_mode()
    def model_for(conf,disable=False):
        method=conf["method"]
        if method in ("Frozen","MLE","K2"):
            return original(conf,disable)
        p=Path(conf["path"])
        assert sha(p)==conf["sha256"]
        s=torch.load(p,weights_only=True,map_location="cpu")
        assert (s["arm"],s["seed"],s["step"],s["source_sha256"])==(method,SEED,conf["step"],engine.START_SHA)
        m=build(method)
        m.load_state_dict(s["model"],strict=True)
        return m.base.cuda().eval()

    engine.model_for=model_for
    base_batch=engine.batch
    def batch(net,grammar,rows,phase,key,c,mode):
        packet=base_batch(net,grammar,rows,phase,key,c,mode)
        scope=f"P91:{SEED}:{phase}:{key}"
        for r,q in zip(packet["records"],rows,strict=True):
            assert r["request_id"]==q["request_id"]
            r.update(sample_id=f"{scope}:{q['candidate_id']:04d}",block=f"{scope}:{q['batch_id']}",cohort_seed=SEED)
        return packet
    engine.batch=batch
    # Cached and full parity are independently validated in src/check90.py.
    for phase in args:
        engine.run(phase)

if __name__=="__main__":
    main()
