"""Optional fixed-geometry MatterSim perf/finite outputs on exact D1 inputs."""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from common77 import EXP,OUT,dump,read,sha
ROOT=EXP.parents[1]/"experiments/20261121_compute-1_mattersim_p13"
sys.path.insert(0,str(ROOT/"src"))
from mattersim_evaluator import make_calculator

CALC={}
WEIGHTS={}

def prepare(size):
    import torch
    torch.set_num_threads(1)
    path=ROOT/"models"/f"mattersim_{size.lower()}"/f"mattersim-v1.0.0-{size}.pth"
    audit=read(ROOT/"audit/loader_compatibility.json")[size.lower()]
    calc,meta=make_calculator(path,audit["weight_sha256"],"cpu")
    CALC[size]=calc
    WEIGHTS[size]=meta

def evaluate(item):
    from pymatgen.core import Structure
    from pymatgen.io.ase import AseAtomsAdaptor
    size,r=item
    i=r["material"]
    start=time.perf_counter()
    try:
        s=Structure.from_dict(r["structure"])
        a=AseAtomsAdaptor.get_atoms(s)
        a.calc=CALC[size]
        e=float(a.get_potential_energy())
        f=a.get_forces()
        stress=a.get_stress()
        if not np.isfinite(e) or not np.isfinite(f).all() or not np.isfinite(stress).all():
            raise ValueError("nonfinite MatterSim result")
        q=dict(status="OK",material=i,n=len(a),cse_eform=r["source_eform_eV_atom"],
            formula=r["formula"],energy_eV=e,energy_eV_atom=e/len(a),forces_eV_A=f.tolist(),stress_eV_A3=stress.tolist(),
            max_force_eV_A=float(np.linalg.norm(f,axis=1).max()),wall_s=time.perf_counter()-start,
            model_sha=WEIGHTS[size]["weight_sha256"],source_structure_sha256=r["final_structure_sha256"])
    except (ValueError,RuntimeError,IndexError,KeyError) as e:
        q=dict(status="FAIL",material=i,error=repr(e),wall_s=time.perf_counter()-start)
    dump(OUT/"evaluation_aux"/size/f"{i}.json",q)
    return q

def main(size):
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    import json
    source=EXP/"P76R_bsp_evaluation_and_training/provenance/evaluation_structures.jsonl"
    panel=[r for r in map(json.loads,source.read_text().splitlines()) if "D1" in r["cohort"]]
    assert len(panel)==len({r["material"] for r in panel})==320
    todo=[(size,r) for r in panel if not (OUT/"evaluation_aux"/size/f"{r['material']}.json").exists()]
    start=time.monotonic()
    if todo:
        with ProcessPoolExecutor(max_workers=4,initializer=prepare,initargs=(size,)) as pool:
            for i,_ in enumerate(pool.map(evaluate,todo,chunksize=4),1):
                if i%32==0:
                    print(size,i,len(todo),flush=True)
    rows=[read(OUT/"evaluation_aux"/size/f"{r['material']}.json") for r in panel]
    good=[r for r in rows if r["status"]=="OK"]
    dump(OUT/"evaluation_aux"/f"{size}_receipt.json",dict(n=len(rows),valid=len(good),source_sha256=sha(source),
         wall_s=time.monotonic()-start,model_sha=good[0]["model_sha"] if good else None,
         median_cpu_sample_s=float(np.median([r["wall_s"] for r in good])) if good else None))
    print("MATTERSIM",size,len(good),len(rows),flush=True)

if __name__=="__main__":
    main(sys.argv[1])
