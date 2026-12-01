"""Stream two frozen CPU proxies, using HTS's existing environment."""
import json
import math
import os
from pathlib import Path
import sys
import time

import torch
from pymatgen.core import Structure

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parent.parent
sys.path.insert(0,str(ROOT/"scripts"))
from property_proxy import get_gap

DEVELOP=json.loads((ROOT/"configs/development.json").read_text())
BOUNDS=DEVELOP["property_bounds"]


def run(rows,out,estimator):
    tmp=out/"proxy.partial"
    with tmp.open("x") as f:
        for row in rows:
            start=time.monotonic()
            r=dict(sample_id=row["sample_id"],status="NO_ENDPOINT",values={},errors={},hit=False,window_hit=False)
            if row["full_reconstruction"]:
                eform=row.get("eform_proxy")
                if eform is not None and math.isfinite(eform):
                    r["values"]["formation_energy_per_atom"]=eform
                else:
                    r["errors"]["formation_energy_per_atom"]="missing or nonfinite estimate"
                try:
                    structure=Structure.from_dict(json.loads((out/row["structure_json"]).read_text()))
                    gap=estimator(structure)
                    if not math.isfinite(gap):
                        raise ValueError("nonfinite HTS bandgap")
                    r["values"]["band_gap"]=gap
                except Exception as exc:
                    r["errors"]["band_gap"]=repr(exc)
                r["status"]="PROXY_FAIL" if r["errors"] else "PASS"
                if set(row["condition"])<=set(r["values"]):
                    errors={k:abs(r["values"][k]-v) for k,v in row["condition"].items()}
                    r["absolute_errors"]=errors
                    r["window_hit"]=all(v<=BOUNDS[k] for k,v in errors.items())
                    r["hit"]=r["window_hit"] and row["reasonable"]
            r["wall_s"]=time.monotonic()-start
            f.write(json.dumps(r,allow_nan=False)+"\n")
    tmp.rename(out/"proxy.jsonl")


if __name__=="__main__":
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    torch.set_num_threads(1)
    estimator=get_gap()
    read=set()
    expected=390
    while len(read)<expected:
        for path in sorted((HERE/"runs").glob("*/*/*/generation/*/evaluation/outcomes.json")):
            if path in read:
                continue
            out=path.parent
            run(json.loads(path.read_text()),out,estimator)
            read.add(path)
            print(len(read),str(out.relative_to(HERE)),flush=True)
        if len(read)<expected:
            state=HERE/"logs/structure_status.txt"
            if state.is_file() and state.read_text().strip()!="0":
                raise RuntimeError("CPU reconstruction stopped before all property requests")
            time.sleep(2)
    assert not torch.cuda.is_initialized()
