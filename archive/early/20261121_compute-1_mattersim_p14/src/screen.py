"""One CPU E/F/S pair per independent candidate, with a persistent sampling ledger."""
import json
import sys
import time

import numpy as np
import torch

from mattersim_evaluator import make_calculator as make_matter
from nequip_evaluator import make_calculator as make_nequip
from p13_adapter import finite_efs
from structure_metrics import ROOT, as_atoms, load, sha, state_sha, write_json


def measure(a,b):
    dF=np.asarray(a["forces_eV_A"])-b["forces_eV_A"]
    dS=np.asarray(a["stress_GPa"])-b["stress_GPa"]
    f=float(np.sqrt(np.mean(np.sum(dF*dF,axis=1))))
    s=float(np.sqrt(np.mean(dS*dS)))
    return {"force_vector_rmse":f,"stress_component_rmse":s,"score":float(np.hypot(f/.10,s/.50))}


def screen(index,count):
    torch.set_num_threads(1)
    lock=load(ROOT/"audit/model_lock.json")
    a,b=lock["1m"],lock["nequip_s"]
    ca,ia=make_matter(a["path"],a["sha256"],"cpu")
    matter_dtype=torch.get_default_dtype()
    cb,ib=make_nequip(b["path"],b["sha256"],"S")
    nequip_dtype=torch.get_default_dtype()
    if (matter_dtype, nequip_dtype)!=(torch.float32,torch.float64):
        raise RuntimeError("Unexpected backend default dtypes")
    write_json(ROOT/f"audit/screen_identity_{index}.json",dict(matter=ia,nequip=ib,default_dtypes=["float32","float64"]))
    reps=load(ROOT/"audit/eligible_representatives.json")[index::count]
    with (ROOT/f"sampling/screen_{index}.jsonl").open("x",buffering=1) as fh:
        for i,r in enumerate(reps):
            row=dict(structure_id=r["structure_id"],input_sha256=r["cif_sha256"],status="FAIL")
            start=time.perf_counter()
            try:
                if sha(r["cif"])!=r["cif_sha256"]:
                    raise ValueError("CIF checksum changed")
                atoms=as_atoms(r["cif"])
                if state_sha(atoms)!=r["state_sha256"]:
                    raise ValueError("Numerical state changed")
                torch.set_default_dtype(matter_dtype)
                x=finite_efs(atoms,ca,False,True)
                torch.set_default_dtype(nequip_dtype)
                y=finite_efs(atoms,cb,False,True)
                row.update(**measure(x,y),status="PASS",cpu_1m=x,cpu_nequip=y)
            except Exception as exc:
                row["error"]=repr(exc)
            row["wall_s"]=time.perf_counter()-start
            fh.write(json.dumps(row,allow_nan=False)+"\n")
            if i%100==0:
                print(index,i,len(reps),row["status"],flush=True)
    assert not torch.cuda.is_initialized()


if __name__=="__main__":
    screen(*map(int,sys.argv[1:]))
