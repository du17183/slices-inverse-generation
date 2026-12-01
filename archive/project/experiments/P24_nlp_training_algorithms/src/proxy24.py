"""Apply the frozen P17 ALIGNN/OAM-L proxy configuration to pilot endpoints."""
import json
import os
from pathlib import Path
import sys
import time

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE.parent/"P17_cross_attention/src"))
from property_eval import get_gap, run

from common24 import read, write


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    torch.set_num_threads(1)
    estimator=get_gap()
    tested=set()
    plan=read(HERE/"configs/design.json")
    expected=len(plan["arms"])*2*plan["sample_count"]//plan["sample_batch"]
    started=time.monotonic()
    while len(tested)<expected:
        for path in sorted((HERE/"runs"/str(plan["seed"])).glob("*/generation/*/evaluation/outcomes.json")):
            if path in tested:
                continue
            run(json.loads(path.read_text()),path.parent,estimator)
            tested.add(path)
            print(len(tested),path.parent.relative_to(HERE),flush=True)
        if len(tested)<expected:
            state=HERE/"logs/structure_exit.txt"
            if state.is_file():
                raise RuntimeError(f"Reconstruction ended with {expected-len(tested)} missing batches")
            time.sleep(1)
    assert not torch.cuda.is_initialized()
    write(HERE/"data/property_receipt.json",dict(batches=expected,seconds=time.monotonic()-started))


if __name__=="__main__":
    main()
