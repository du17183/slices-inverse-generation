"""Run the frozen CPU reconstruction or predictor on a P78 panel."""
import argparse
import os
import sys
from common79 import phase,arm_manifest
def main():
    p=argparse.ArgumentParser()
    p.add_argument("kind",choices=("reconstruction","alignn"))
    p.add_argument("panel",choices=("dev","test","comparability"))
    a=p.parse_args()
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    out=phase(a.panel)
    keys=tuple(arm_manifest(a.panel))
    if a.kind=="reconstruction":
        import reconx
        reconx.OUT=out
        reconx.CASES=keys
        sys.argv=[sys.argv[0],"formal"]
        reconx.main()
    else:
        import score77
        score77.OUT=out
        score77.cases=lambda _:keys
        score77.main(78)


if __name__=="__main__":
    main()
