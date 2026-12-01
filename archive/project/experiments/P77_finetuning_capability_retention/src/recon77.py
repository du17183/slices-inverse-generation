"""Run the archived reconstruction in an isolated P77 result tree."""
import os
import sys
from common77 import OUT,cases,read,dump
import reconx

if __name__=="__main__":
    step=int(sys.argv[1])
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    (OUT/"reconstruction").mkdir(exist_ok=True)
    reconx.OUT=OUT
    reconx.CASES=tuple(cases(step))
    sys.argv=[sys.argv[0],"formal"]
    reconx.main()
    dump(OUT/"reconstruction"/f"receipt_{step}.json",read(OUT/"reconstruction/formal_receipt.json"))
