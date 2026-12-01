"""Stream P86's reconstruction and scoring on a fixed share of host CPU cores."""
import os
import signal
import sys

from common87 import activate,RUNS

def main():
    stage,seed,phase=sys.argv[1:]
    seed=int(seed)
    out=activate(seed)
    from core86 import manifest
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    root=out/phase
    cases=tuple(manifest(phase))
    assert cases

    def stop(*_):
        raise KeyboardInterrupt("P87 CPU worker stopped")

    signal.signal(signal.SIGTERM,stop)
    if stage=="reconstruction":
        import reconx
        reconx.OUT=root
        reconx.CASES=cases
        previous=reconx.choose_cpus
        reconx.choose_cpus=lambda _,count: previous(24+RUNS.index(seed)*18,min(count,18))
        sys.argv=[sys.argv[0],"formal"]
        reconx.main()
    elif stage=="alignn":
        import score77
        score77.OUT=root
        score77.cases=lambda _:cases
        score77.main(87)
    elif stage=="statistics":
        import stats86
        from concurrent.futures import ProcessPoolExecutor
        stats86.old.ProcessPoolExecutor=lambda max_workers:ProcessPoolExecutor(max_workers=min(max_workers,8))
        stats86.run(phase)
    else:
        raise ValueError(stage)

if __name__=="__main__":
    main()
