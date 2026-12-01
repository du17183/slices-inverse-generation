"""Apply frozen ALIGNN or P0 to exactly the same valid relaxed JSON and CIF."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from pathlib import Path
import os
import sys
import time
import math

from common97 import *


def init(kind):
    global predict,identity
    import torch
    torch.set_num_threads(1)
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    if kind=="ALIGNN":
        exp76r=next(EXP.glob("P76R_*"))
        sys.path.insert(0,str(exp76r/"src"))
        from predict76r import official_predict
        predict,identity=official_predict()
        old=read(EXP/"P76_bidirectional_structure_property_mattergpt/evaluators/alignn_runtime_identity.json")
        assert identity==old["ALIGNN_eform"]["weights_sha"]
    else:
        from pymatgen.io.ase import AseAtomsAdaptor
        from slices.relax_backends import _load_calculator
        weight=ROOT/"runtime/cache/slices_nequip/NequIP-OAM-L-0.1__torchscript__cpu__torch2.9.0__nequip0.17.1.nequip.pth"
        identity=sha(weight)
        assert identity=="d5471e528161b67b74391917e190aefcac87b4dc8650eb7b2af4ec56aa6bd04e"
        mu=read(ROOT/"repositories/SLICES-v4.0.2/MatterGPT/2_decode/workflow/chemPotMP.json")
        calculator=_load_calculator(str(weight),"cpu")
        def predict(s):
            at=AseAtomsAdaptor.get_atoms(s)
            at.calc=calculator
            c=s.composition.get_el_amt_dict()
            return float(at.get_potential_energy())/len(at)-sum(c[e]*mu[e] for e in c)/sum(c.values())


def run(job):
    key,kind,f=job
    dst=T/"proxies"/kind/key/f.parent.name
    output=dst.with_suffix(".json")
    old=read(f)
    eligible=old["status"]=="UNIQUE_CIF"
    if output.is_file():
        saved=read(output)
        assert saved["sample_id"]==old["sample_id"] and saved["input_cif"]==old["cif_sha256"] and saved["weights_sha"]==identity
        return saved["state"]
    predicted=None
    cause=None
    start=time.monotonic()
    if not eligible:
        state="INELIGIBLE"
    else:
        assert sha(old["cif"])==old["cif_sha256"] and sha(old["structure_json"])==old["structure_sha256"]
        from pymatgen.core import Structure
        try:
            predicted=float(predict(Structure.from_dict(read(old["structure_json"]))))
            if not math.isfinite(predicted):
                raise ValueError("Nonfinite frozen property estimate")
        except (RuntimeError,ValueError,KeyError,TypeError,IndexError,ArithmeticError) as exc:
            state="EVALUATOR_UNSUPPORTED"
            predicted=None
            cause=repr(exc)
        else:
            state="PASS"
    dump(output,dict(sample_id=old["sample_id"],input_cif=old["cif_sha256"],
         input_structure=old.get("structure_sha256"),prediction=predicted,state=state,error=cause,
         kind=kind,weights_sha=identity,wall_s=time.monotonic()-start))
    import torch
    assert not torch.cuda.is_initialized()
    return state


def main(kind,n):
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    keys=[cell_id(seed,arm,i) for seed in SEEDS for arm in ARMS for i in range(4)]
    seen=set()
    pending=set()
    tally=Counter()
    start=time.monotonic()
    last=start
    with ProcessPoolExecutor(max_workers=n,initializer=init,initargs=(kind,)) as pool:
        while len(seen)<48*N or pending:
            if len(pending)<n*10:
                for key in keys:
                    for f in sorted((T/"reconstruction"/key).glob("*/receipt.json")):
                        if f not in seen:
                            pending.add(pool.submit(run,(key,kind,f)))
                            seen.add(f)
                        if len(pending)>=n*12:
                            break
                    if len(pending)>=n*12:
                        break
            if pending:
                done,pending=wait(pending,timeout=.5,return_when=FIRST_COMPLETED)
                for p in done:
                    tally[p.result()]+=1
                total=sum(tally.values())
                if done:
                    last=time.monotonic()
                    if total%200<len(done):
                        print(kind,total,48*N,dict(tally),flush=True)
            else:
                if time.monotonic()-last>2400:
                    raise TimeoutError("No frozen reconstruction feed or proxy progress")
                time.sleep(1)
    assert sum(tally.values())==48*N
    dump(M/f"{kind}_done.json",dict(status="PASS",kind=kind,workers=n,wall_s=time.monotonic()-start,n=48*N,counts=tally))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("kind",choices=("ALIGNN","P0"))
    p.add_argument("--workers",type=int,default=6)
    a=p.parse_args()
    main(a.kind,a.workers)
