"""Run only the frozen P13 four-structure panel using existing ASE calculators."""
import argparse
import gc
import json
import os
import socket
import subprocess
import threading
import time
import traceback

import numpy as np
from ase.filters import FrechetCellFilter
from ase.io import write
from ase.optimize import FIRE
from ase.units import GPa
from pymatgen.io.ase import AseAtomsAdaptor

from structure_metrics import ROOT, as_atoms, basic_geometry, describe, load, policy, sha
from structure_metrics import short_distances, state_sha, write_json


def gpu_check(plan):
    p = plan["gpu"]
    if socket.gethostname() != p["hostname"] or os.environ.get("CUDA_VISIBLE_DEVICES") != "3":
        raise RuntimeError("Incorrect host or CUDA visibility")
    args = ["nvidia-smi","-i", "3","--format=csv,noheader,nounits"]
    line = subprocess.check_output(args + [
        "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu,driver_version"], text=True)
    values = [x.strip() for x in line.strip().split(",")]
    if values[0] != "3" or values[1] != p["uuid"] or "H20" not in values[2]:
        raise RuntimeError("GPU index or identity mismatch")
    processes = subprocess.check_output(args + [
        "--query-compute-apps=gpu_uuid,pid,used_memory"], text=True).splitlines()
    external = [r for r in processes if r.strip() and int(r.split(",")[1]) != os.getpid()]
    if external:
        raise RuntimeError(f"GPU3 gained another compute process: {external}")
    return dict(physical_index=3, uuid=values[1], name=values[2], total_MiB=int(values[3]),
                used_MiB=int(values[4]), gpu_util_pct=int(values[5]), driver=values[6],
                processes=processes, epoch=time.time())


class Monitor:
    def __init__(self, plan, path):
        self.plan, self.path = plan, path
        self.stop_flag = threading.Event()
        self.error = None

    def watch(self):
        with self.path.open("x", buffering=1) as f:
            while not self.stop_flag.is_set():
                try:
                    f.write(json.dumps(gpu_check(self.plan))+"\n")
                except Exception as exc:
                    self.error = repr(exc)
                    f.write(json.dumps(dict(epoch=time.time(), error=self.error))+"\n")
                    break
                self.stop_flag.wait(.5)

    def check(self):
        if self.error:
            raise RuntimeError(self.error)

    def __enter__(self):
        self.t = threading.Thread(target=self.watch, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *_exc):
        self.stop_flag.set()
        self.t.join()


def isolate_visibility(torch, plan):
    probe = gpu_check(plan)
    if probe["used_MiB"] != 0:
        raise RuntimeError(f"GPU3 not empty before CUDA: {probe}")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Could not expose exactly one authorized CUDA device")
    prop = torch.cuda.get_device_properties(0)
    uuid = getattr(prop, "uuid", None)
    if uuid is not None and str(uuid).removeprefix("GPU-") != probe["uuid"].removeprefix("GPU-"):
        raise RuntimeError(f"CUDA runtime physical UUID mismatch: {uuid}")
    if "H20" not in prop.name:
        raise RuntimeError(f"Wrong CUDA device: {prop.name}")
    return {**probe, "cuda_name":prop.name, "capability":list(torch.cuda.get_device_capability(0)),
            "compiled_cuda":torch.version.cuda, "torch":torch.__version__}


def geometry(plan, formula, state="input"):
    name = "normalized.json" if state == "input" else "pbe_final.json"
    return as_atoms(ROOT / "structures" / formula / name)


def finite_efs(atoms, calc, gpu, fresh):
    import torch

    if fresh:
        calc.reset()
    atoms.calc = calc
    if gpu:
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
    t0, c0 = time.perf_counter(), time.process_time()
    energy = float(atoms.get_potential_energy())
    force = atoms.get_forces()
    stress = atoms.get_stress(voigt=False)/GPa
    if gpu:
        e1.record()
        e1.synchronize()
    wall, cpu = time.perf_counter()-t0, time.process_time()-c0
    if force.shape != (len(atoms),3) or stress.shape != (3,3):
        raise ValueError("Wrong force or stress dimensions")
    if not all(np.isfinite(x).all() for x in (energy,force,stress)):
        raise ValueError("Nonfinite energy, force or stress")
    return dict(energy_eV=energy, energy_per_atom_eV=energy/len(atoms), forces_eV_A=force.tolist(),
                stress_GPa=stress.tolist(), max_force_eV_A=float(np.linalg.norm(force,axis=1).max()),
                max_abs_stress_GPa=float(np.abs(stress).max()), wall_s=wall, process_cpu_s=cpu,
                cuda_event_s=e0.elapsed_time(e1)/1000 if gpu else None,
                state_sha256=state_sha(atoms))


def alloc(gpu, reset=False):
    if not gpu:
        return {}
    import torch
    if reset:
        torch.cuda.reset_peak_memory_stats()
        return {}
    return {"peak_allocated_MiB":torch.cuda.max_memory_allocated()/2**20,
            "peak_reserved_MiB":torch.cuda.max_memory_reserved()/2**20}


def guarded(atoms, base, plan):
    g = basic_geometry(atoms)
    bounds=plan["guard"]
    ratio = g["volume_A3"]/base["volume_A3"]
    if not bounds["volume_ratio_min"] <= ratio <= bounds["volume_ratio_max"] or g["cell_condition"] > bounds["max_cell_condition"]:
        raise ValueError(f"Cell guard: volume ratio {ratio}, condition {g['cell_condition']}")
    g.update(short_distances(atoms))
    shortest = g["min_periodic_distance_A"]
    if shortest < max(bounds["min_periodic_distance_A"],bounds["min_initial_distance_ratio"]*base["min_periodic_distance_A"]):
        raise ValueError(f"Periodic separation guard: {shortest} Å")
    return g


def single_point(atoms, calc, path, plan, gpu, context, repetitions):
    path.mkdir()
    alloc(gpu,reset=True)
    start, now = time.time(), time.perf_counter()
    try:
        context()
        first = finite_efs(atoms,calc,gpu,True)
        repeats=[finite_efs(atoms,calc,gpu,True) for _ in range(repetitions)]
        head = dict(status="PASS", cold_calc=first, warm=repeats,
                    start_epoch=start,end_epoch=time.time(),wall_s_total=time.perf_counter()-now,**alloc(gpu))
        write_json(path/"result.json",head)
        return head
    except Exception as exc:
        write_json(path/"result.json", dict(status="FAIL", error=repr(exc), traceback=traceback.format_exc(),
                   start_epoch=start,end_epoch=time.time(),**alloc(gpu)))
        raise


def relax(s, calc, directory, plan, mode, gpu, context, smoke=False):
    directory.mkdir()
    t0, absolute, c0 = time.perf_counter(), time.time(),time.process_time()
    atoms=as_atoms(s)
    calc.reset()
    atoms.calc=calc
    write(directory/"before.extxyz", atoms, write_results=False)
    write_json(directory/"before.json", AseAtomsAdaptor.get_structure(atoms).as_dict())
    opt_policy=plan["optimizer"]
    base=describe(atoms,plan)
    atoms_like=FrechetCellFilter(atoms, exp_cell_factor=len(atoms), scalar_pressure=0.) if mode=="cell" else atoms
    opt=FIRE(atoms_like,logfile=str(directory/"opt.log"),dt=opt_policy["dt"],maxstep=opt_policy["maxstep"])
    alloc(gpu,reset=True)
    last=None
    best_status="STEP_CAP"
    exc_repr=None
    rows=[]
    try:
        with (directory/"steps.jsonl").open("x",buffering=1) as trace:
            for step in range(2 if smoke else opt_policy["steps"]+1):
                context()
                write(directory/"trajectory.extxyz", atoms, format="extxyz", append=True, write_results=False)
                diag=guarded(atoms,base,plan)
                pred=finite_efs(atoms,calc,gpu,False)
                last=pred
                row=dict(step=step, **diag,**pred)
                rows.append(row)
                trace.write(json.dumps(row,allow_nan=False)+"\n")
                f_ok=pred["max_force_eV_A"]<=opt_policy["fmax_eV_A"]
                s_ok=mode=="fixed" or pred["max_abs_stress_GPa"]<=opt_policy["max_abs_stress_GPa"]
                if not smoke and f_ok and s_ok:
                    best_status="CONVERGED_INITIAL" if step==0 else "CONVERGED"
                    break
                if step==(1 if smoke else opt_policy["steps"]):
                    if smoke:
                        best_status="SMOKE_ONE_STEP"
                    break
                opt.log(opt.optimizable.get_gradient())
                opt.step()
                opt.nsteps+=1
    except Exception as exc:
        exc_repr=repr(exc)
        best_status="FAIL"
        (directory/"failure.log").write_text(traceback.format_exc())
    finally:
        opt.close()
    output=dict(status=best_status, error=exc_repr, steps=opt.nsteps, initial=rows[0] if rows else None,
                final=last, start_epoch=absolute,end_epoch=time.time(), wall_s_total=time.perf_counter()-t0,
                process_cpu_s=time.process_time()-c0, **alloc(gpu))
    try:
        output["geometry"]=describe(atoms,plan)
        if state_sha(atoms)!=output["geometry"]["state_sha256"]:
            raise ValueError("Output identity mismatch")
        write(directory/"after.extxyz",atoms,write_results=False)
        write_json(directory/"after.json",AseAtomsAdaptor.get_structure(atoms).as_dict())
        cif=AseAtomsAdaptor.get_structure(atoms)
        cif.to(filename=str(directory/"after.cif"))
    except Exception as exc:
        output.update(status="FAIL", endpoint_export_error=repr(exc))
        (directory/"endpoint_failure.log").write_text(traceback.format_exc())
    write_json(directory/"result.json",output)
    return output


def load_arm(arm,lock):
    t0=time.perf_counter()
    rec=lock[arm]
    if arm in ("1m","5m"):
        from mattersim_evaluator import make_calculator
        calc,identity=make_calculator(rec["path"],rec["sha256"],"cuda:0")
    else:
        from nequip_evaluator import make_calculator
        calc,identity=make_calculator(rec["path"],rec["sha256"],arm[-1].upper())
    return calc, {**identity,"load_wall_s":time.perf_counter()-t0}


def smoke(arm,plan,lock,monitor):
    p=ROOT/"audit/smoke"/arm
    p.mkdir(parents=True)
    calc,identity=load_arm(arm,lock)
    write_json(p/"identity.json",identity)
    a=geometry(plan,"Si")
    u=single_point(a,calc,p/"single",plan,True,monitor.check,0)
    r=relax(a,calc,p/"one_step",plan,"fixed",True,monitor.check,smoke=True)
    if r["status"]!="SMOKE_ONE_STEP":
        raise RuntimeError(f"Smoke optimizer failed: {r['status']}")
    import torch
    retained_before = torch.cuda.memory_allocated()
    a.calc = None
    del calc
    from mattersim_evaluator import release_cuda
    release_cuda()
    retained_after = torch.cuda.memory_allocated()
    if retained_after >= retained_before:
        raise RuntimeError("Releasing calculator did not release any live CUDA tensors")
    calc,id2=load_arm(arm,lock)
    again=single_point(geometry(plan,"Si"),calc,p/"reload",plan,True,monitor.check,0)
    a,b=u["cold_calc"],again["cold_calc"]
    deltas={key:float(np.max(np.abs(np.asarray(a[k])-np.asarray(b[k])))) for key,k in
            (("energy_eV","energy_eV"),("force_eV_A","forces_eV_A"),("stress_GPa","stress_GPa"))}
    passed=identity["weight_sha256"]==id2["weight_sha256"] and all(
           v<=plan["smoke_reload_tolerances"][k] for k,v in deltas.items())
    write_json(p/"gate.json",dict(pass_gate=passed, reload_deltas=deltas, second_load=id2,
               memory_allocated_before_unload_B=retained_before, memory_allocated_after_unload_B=retained_after))
    if not passed:
        raise RuntimeError(f"Smoke reloading mismatch: {deltas}")
    del calc
    release_cuda()


def run_arm(arm,plan,lock,monitor=None):
    context=monitor.check if monitor else lambda: None
    gpu=arm in ("1m","5m")
    context()
    calc,identity=load_arm(arm,lock)
    write_json(ROOT/"audit"/f"identity_{arm}.json",identity)
    stages=ROOT/"single_point"/arm
    relaxroot=ROOT/"relaxation"/arm
    for f in plan["structures"]:
        info=load(ROOT/"audit/source_manifest.json")["inputs"][f]
        p=stages/f
        p.mkdir()
        before=geometry(plan,f)
        if state_sha(before)!=info["raw_descriptor"]["state_sha256"]:
            raise ValueError("Frozen input state identity mismatch")
        for kind in ("input","pbe_final"):
            if kind=="pbe_final" and not info["dft_final_exists"]:
                continue
            try:
                single_point(geometry(plan,f,kind),calc,p/kind,plan,gpu,context,
                             plan["timing_repeats_warm"] if kind=="input" else 0)
            except Exception:
                context()
                if kind=="input":
                    break
        # Run both optimizations from the same frozen input, for the actual relaxation models only.
        if arm!="nequip_l" and load(p/"input/result.json")["status"]=="PASS":
            out=relaxroot/f
            out.mkdir()
            for mode in ("fixed","cell"):
                context()
                relax(before,calc,out/mode,plan,mode,gpu,context)
        context()
    del calc
    if gpu:
        from mattersim_evaluator import release_cuda
        release_cuda()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=["smoke_gpu","formal_gpu","nequip_cpu","nequip_repair"])
    args=ap.parse_args()
    import torch

    torch.set_num_threads(1)
    plan=policy()
    lock=load(ROOT/"audit/model_lock.json")
    file=ROOT/"audit"/f"{args.stage}_status.json"
    try:
        if args.stage in ("nequip_cpu","nequip_repair"):
            if os.environ.get("CUDA_VISIBLE_DEVICES")!="":
                raise RuntimeError("Expected hidden CUDA")
            if args.stage=="nequip_cpu":
                for arm in ("nequip_s","nequip_l"):
                    run_arm(arm,plan,lock)
            else:
                calc, info = load_arm("nequip_s",lock)
                for f,mode in (("NaCl","cell"),("Ag2S2","fixed"),("Ag2S2","cell")):
                    old = ROOT/"audit/attempt_001/nequip_failed"/f/mode
                    if "Optimizer.log() missing" not in (old/"failure.log").read_text():
                        raise RuntimeError("Only the verified logger mismatch may be replayed")
                    s = geometry(plan,f)
                    rel = relax(s,calc,ROOT/"relaxation/nequip_s"/f/mode,plan,mode,False,lambda:None)
                    if rel["status"] == "FAIL":
                        raise RuntimeError(f"NequIP branch {f}/{mode} failed after logger repair")
            if torch.cuda.is_initialized():
                raise RuntimeError("Unexpected CPU-context use of CUDA")
        else:
            write_json(ROOT/"audit"/f"{args.stage}_preflight.json",isolate_visibility(torch,plan))
            if args.stage=="formal_gpu" and not all(load(ROOT/"audit/smoke"/a/"gate.json")["pass_gate"] for a in ("1m","5m")):
                raise RuntimeError("Both reload smoke gates must pass")
            with Monitor(plan,ROOT/"performance"/f"{args.stage}_monitor.jsonl") as monitor:
                for arm in ("1m","5m"):
                    monitor.check()
                    if args.stage=="smoke_gpu":
                        smoke(arm,plan,lock,monitor)
                    else:
                        run_arm(arm,plan,lock,monitor)
                monitor.check()
        write_json(file,dict(status="PASS"))
    except Exception as exc:
        write_json(file,dict(status="STOP",error=repr(exc),traceback=traceback.format_exc()))
        raise


if __name__=="__main__":
    main()
