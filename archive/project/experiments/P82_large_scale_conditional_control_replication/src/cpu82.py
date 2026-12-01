"""CPU-only legacy SLI2Cry and the previously frozen official ALIGNN route."""
import argparse
import os
import signal
import sys

from core82 import OUT,PHASES
from panels82 import manifest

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
        sys.argv=[sys.argv[0],"formal"]
        reconx.main()
    else:
        import score77
        score77.OUT=root
        score77.cases=lambda _:cases
        score77.main(82)

if __name__=="__main__":
    main()
