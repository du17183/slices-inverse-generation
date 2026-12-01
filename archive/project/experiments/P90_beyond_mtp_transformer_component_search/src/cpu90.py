"""Native P87 reconstruction, frozen ALIGNN and set-aware P86 statistics."""
import os
import sys

from common90 import *

def run():
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    mode,phase=sys.argv[1:]
    bind_core()
    root=ROOT/phase
    cases=tuple(core86.manifest(phase))
    if mode=="reconstruction":
        import reconx
        reconx.OUT=root
        reconx.CASES=cases
        choose=reconx.choose_cpus
        reconx.choose_cpus=lambda offset,count:choose(offset,68)
        sys.argv=[sys.argv[0],"formal"]
        reconx.main()
    elif mode=="alignn":
        import score77
        score77.OUT=root
        score77.cases=lambda _:cases
        score77.main(90)
    elif mode=="statistics":
        import stats86
        from concurrent.futures import ProcessPoolExecutor
        stats86.old.ProcessPoolExecutor=lambda max_workers:ProcessPoolExecutor(max_workers=min(max_workers,12))
        stats86.run(phase)
    else:
        raise ValueError(mode)

if __name__=="__main__":
    run()
