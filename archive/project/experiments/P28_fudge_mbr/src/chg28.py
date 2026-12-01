"""Run the previously archived CHGNet weight on paired CPU geometries."""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import time
import sys

from io28 import HERE,ROOT,digest,read,dump,csv_out

sys.path.append(str(ROOT.parent/"mattergen_v1/.venv/lib/python3.10/site-packages"))
import torch
import ase.constraints
from ase.filters import ExpCellFilter
if not hasattr(ase.constraints,"ExpCellFilter"):
    ase.constraints.ExpCellFilter=ExpCellFilter
from chgnet.model.model import CHGNet
from pymatgen.core import Structure

WEIGHT=ROOT.parent/"mattergen_v1/.cache/models/chgnet/0.3.0/chgnet_0.3.0_e29f68s314m37.pth.tar"
NET=None


def init():
    global NET
    torch.set_num_threads(1)
    raw=torch.load(WEIGHT,map_location="cpu",weights_only=True)
    NET=CHGNet.from_dict(raw["model"]).eval().cpu()
    assert not torch.cuda.is_initialized()


def forward(r):
    try:
        s=Structure.from_str(r["value"],fmt="cif") if r["format"]=="cif" else Structure.from_dict(r["value"])
        # The released API uses an inference context internally with the energy-only task.
        prediction=NET.predict_structure(s,task="e")
        return dict(id=r["id"],cohort=r["cohort"],raw=float(prediction["e"]),error="")
    except (ValueError,RuntimeError,KeyError,TypeError,ArithmeticError) as e:
        return dict(id=r["id"],cohort=r["cohort"],raw=None,error=f"{type(e).__name__}: {e}")


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    req=HERE/"data/chgnet_requests.json"
    data=read(req)
    start=time.monotonic()
    workers=12
    out=[]
    with ProcessPoolExecutor(max_workers=workers,initializer=init) as pool:
        for i,r in enumerate(pool.map(forward,data,chunksize=4),1):
            out.append(r)
            if i%100==0:
                print("CHGNet second proxy",i,len(data),flush=True)
    csv_out(HERE/"data/chgnet_raw_cpu.csv",out)
    dump(HERE/"data/chgnet_cpu_receipt.json",dict(count=len(data),seconds=time.monotonic()-start,workers=workers,
        weight=str(WEIGHT),weight_sha=digest(WEIGHT),model_code=str(Path(__import__("chgnet.model.model",fromlist=["CHGNet"]).__file__)),
        tor_version=str(torch.__version__),weight_load="weights_only=True",failures=sum(r["raw"] is None for r in out),
        request_sha256=digest(req)))


if __name__=="__main__":
    main()
