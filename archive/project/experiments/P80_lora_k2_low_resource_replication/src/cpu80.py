"""Drive the untouched CPU reconstruction and the frozen ALIGNN evaluation."""
import argparse
import os
import signal
import sys

from common80 import OUT
from panel80 import PHASES,phase_manifest


def main():
    p=argparse.ArgumentParser()
    p.add_argument("work",choices=("reconstruction","alignn"))
    p.add_argument("phase",choices=PHASES)
    a=p.parse_args()
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    def stop(signum,frame):
        raise KeyboardInterrupt("P80 phase stopped")
    signal.signal(signal.SIGTERM,stop)
    out=OUT/a.phase
    cases=tuple(phase_manifest(a.phase))
    if a.work=="reconstruction":
        import reconx
        reconx.OUT=out
        reconx.CASES=cases
        sys.argv=[sys.argv[0],"formal"]
        reconx.main()
    else:
        import score77
        score77.OUT=out
        score77.cases=lambda _:cases
        score77.main(80)


if __name__=="__main__":
    main()
