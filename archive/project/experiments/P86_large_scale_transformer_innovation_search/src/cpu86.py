"""CPU-only legacy SLI2Cry and the previously frozen official ALIGNN route."""
import argparse
import os
import signal
import sys

from core86 import OUT,PHASES
from core86 import manifest

def main():
    p=argparse.ArgumentParser()
    p.add_argument("type",choices=("reconstruction","alignn"))
    p.add_argument("phase",choices=PHASES)
    args=p.parse_args()
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    def stop(*_):
        raise KeyboardInterrupt("P82 CPU worker stopped")
    signal.signal(signal.SIGTERM,stop)
    root=OUT/args.phase
    cases=tuple(manifest(args.phase))
    if args.type=="reconstruction":
        import reconx
        reconx.OUT=root
        reconx.CASES=cases
        # Keep the frozen worker, backend, and timeout on distinct physical cores.
        physical=reconx.choose_cpus
        reconx.choose_cpus=lambda offset,count: physical(offset,min(54,max(count,len(physical(0,180))-36)))
        sys.argv=[sys.argv[0],"formal"]
        reconx.main()
    else:
        import score77
        score77.OUT=root
        score77.cases=lambda _:cases
        score77.main(86)

if __name__=="__main__":
    main()
