"""Benchmark native multi-graph E/F/S batch inference with a serial equivalence gate."""
import argparse
import json
import os
import time
import traceback

import numpy as np
import torch
from ase.stress import full_3x3_to_voigt_6_stress, voigt_6_to_full_3x3_stress
from mattersim.datasets.utils.build import build_dataloader
from mattersim.forcefield.potential import batch_to_dict

from p13_adapter import Monitor, alloc, finite_efs, isolate_visibility
from paired_evaluation import DIRS, calculator, load_original, sample_check
from structure_metrics import ROOT, as_atoms, load, policy, state_sha, write_json

P13=ROOT.parent/"20261121_compute-1_mattersim_p13"


def external(arm,c,gpu,monitor):
    dest=ROOT/"audit"/"PBE_controls"/arm
    dest.mkdir(parents=True)
    for f in ("Si","NaCl","BaS"):
        sample_check(monitor)
        p=P13/"structures"/f
        a=as_atoms(p/"pbe_final.json")
        ref=load(p/"pbe_pbe_final_efs.json")
        out=finite_efs(a,c,gpu,True)
        if out["state_sha256"]!=ref["state_sha256"]:
            raise ValueError("PBE reference state mismatch")
        out["pbe"]=ref
        write_json(dest/f"{f}.json",out)


def batch_once(c, atoms, n, ids, monitor):
    t=time.perf_counter()
    cpu=time.process_time()
    cfg=c.potential.model.model_args
    loader=build_dataloader(atoms, cutoff=cfg["cutoff"],threebody_cutoff=cfg["threebody_cutoff"],
                            batch_size=n,only_inference=True,shuffle=False,num_workers=0)
    prep=time.perf_counter()-t
    values=[]
    event=0.
    for g in loader:
        sample_check(monitor)
        num=list(map(int,g.num_atoms.tolist()))
        if num != [len(x) for x in atoms[len(values):len(values)+len(num)]]:
            raise ValueError("Batch graph sizes or order mismatch")
        before,after=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        before.record()
        x=batch_to_dict(g,device="cuda:0")
        r=c.potential.forward(x,include_forces=True,include_stresses=True)
        after.record()
        after.synchronize()
        event+=before.elapsed_time(after)/1000
        energy=r["total_energy"].detach().cpu().numpy()
        force=r["forces"].detach().cpu().numpy()
        stress=r["stresses"].detach().cpu().numpy()
        if not all(np.isfinite(a).all() for a in (energy,force,stress)):
            raise ValueError("Nonfinite batch E/F/S")
        if energy.shape!=(len(num),) or force.shape!=(sum(num),3) or stress.shape!=(len(num),3,3):
            raise ValueError(f"Batch shape mismatch {energy.shape} {force.shape} {stress.shape}")
        for e,f,s in zip(energy,np.split(force,np.cumsum(num)[:-1]),stress):
            # Match the actual calculator convention by applying its symmetric Voigt projection.
            st=voigt_6_to_full_3x3_stress(full_3x3_to_voigt_6_stress(s))
            values.append(dict(structure_id=ids[len(values)],energy_eV=float(e),forces_eV_A=f.tolist(),stress_GPa=st.tolist()))
    if len(values)!=len(ids):
        raise RuntimeError("Batch dropped at least one graph")
    elapsed=time.perf_counter()-t
    return dict(wall_s=elapsed,cpu_process_s=time.process_time()-cpu,cpu_graph_loading_s=prep,
                cuda_timeline_s=event,throughput=len(ids)/elapsed,values=values)


def bench(arm,c,plan,monitor):
    manifest=load(ROOT/"sampling/manifest.json")
    ids=[r["structure_id"] for r in manifest]
    fields=("energy_eV","forces_eV_A","stress_GPa")
    tests=[plan["engineering"][k] for k in ("batch_energy_abs_eV","batch_force_component_abs_eV_A","batch_stress_component_abs_GPa")]
    serial=[]
    for i in ids:
        r=load(ROOT/"single_point"/DIRS[arm]/i/"result.json")
        if r["status"]!="PASS":
            raise RuntimeError("Bench fixed panel requires finite formal single-points")
        serial.append(r)
    bench_dir=ROOT/"performance/batch"/arm
    bench_dir.mkdir(parents=True)
    for batch_size in (1,4,8,16):
        results=[]
        status="FAIL"
        err=None
        t0=time.time()
        try:
            atoms=[load_original(r)[1] for r in manifest]
            alloc(True,reset=True)
            for rep in range(3):
                res=batch_once(c,atoms,batch_size,ids,monitor)
                maxerr={k:max(float(np.max(np.abs(np.asarray(y[k])-x[k]))) for y,x in zip(res["values"],serial)) for k in fields}
                res.update(max_component_differences=maxerr,ev_ok=all(maxerr[k]<=lim for k,lim in zip(fields,tests)))
                results.append(res)
            status="PASS" if all(r["ev_ok"] for r in results) else "EQUIVALENCE_FAIL"
        except Exception as exc:
            err=repr(exc)
            (bench_dir/f"batch{batch_size}_error.log").write_text(traceback.format_exc())
        write_json(bench_dir/f"batch{batch_size}.json",dict(batch_size=batch_size,status=status,error=err,
                   start_epoch=t0,end_epoch=time.time(),results=results,**alloc(True)))
        print(arm,batch_size,status,err,flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--cpu-pbe-only",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(1)
    lock=load(ROOT/"audit/model_lock.json")
    plan=policy()
    if a.cpu_pbe_only:
        assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
        c,_=calculator("nequip_s",lock)
        external("nequip_s",c,False,None)
        assert not torch.cuda.is_initialized()
        return
    write_json(ROOT/"audit/batch_gpu_preflight.json",isolate_visibility(torch,plan))
    with Monitor(plan,ROOT/"performance/batch_gpu_monitor.jsonl") as monitor:
        for arm in ("1m","5m"):
            c,_=calculator(arm,lock)
            external(arm,c,True,monitor)
            bench(arm,c,plan,monitor)
            del c
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        monitor.check()


if __name__=="__main__":
    main()
