"""Apply the same ASE protocol to 64 frozen inputs on three verified backends."""
import argparse
import json
import os
import shutil
import sys
import time
import traceback
from contextlib import nullcontext

import numpy as np
import psutil
import torch
from ase.filters import FrechetCellFilter
from ase.geometry import find_mic
from ase.optimize import FIRE
from pymatgen.io.ase import AseAtomsAdaptor

from dataset import pairs
from mattersim_evaluator import make_calculator as make_matter, release_cuda
from nequip_evaluator import make_calculator as make_nequip
from p13_adapter import Monitor, alloc, finite_efs, isolate_visibility
from structure_metrics import ROOT, as_atoms, basic_geometry, load, policy, sha, state_sha, write_json

DIRS={"1m":"mattersim_1m","5m":"mattersim_5m","nequip_s":"nequip"}


class GeometryGuard(Exception):
    def __init__(self, codes, metrics):
        super().__init__("hard geometry guard "+",".join(codes))
        self.codes,self.metrics=codes,metrics


def composition_pairs(atoms):
    r,i,j,d=pairs(atoms)
    z=atoms.numbers
    by_pair={}
    for x,y,m in zip(z[i],z[j],d):
        k=f"{min(x,y)}:{max(x,y)}"
        by_pair[k]=min(by_pair.get(k,float("inf")),float(m))
    links=d<=1.2*(r[i]+r[j])
    per_type=np.zeros((len(atoms),max(z)+1),dtype=np.int64)
    np.add.at(per_type,(i[links],z[j[links]]),1)
    info=dict(min_periodic_distance_A=float(min(d)),pair_min_A=by_pair,coordination=per_type.tolist(),
              mean_coordination=float(per_type.sum(axis=1).mean()))
    return info,bool(np.any(d<.52*(r[i]+r[j])))


def geom_state(atoms, bounds, base=None):
    try:
        g=basic_geometry(atoms)
    except Exception as exc:
        raise GeometryGuard(["D"],{"exception":str(exc)}) from exc
    # Check volume and singular values before enumerating images.
    flags=[]
    if g["cell_condition"]>bounds["max_cell_condition"]:
        flags.append("D")
    if base:
        ratio=g["volume_A3"]/base["volume_A3"]
        if ratio<bounds["volume_ratio_min"]:
            flags.append("B")
        if ratio>bounds["volume_ratio_max"]:
            flags.append("C")
    if flags:
        raise GeometryGuard(flags,g)
    p,hit=composition_pairs(atoms)
    g.update(p)
    if hit or (base and any(d<bounds["per_pair_minimum_retention"]*base["pair_min_A"].get(k,0) for k,d in p["pair_min_A"].items())):
        raise GeometryGuard(["A"],g)
    return g


def movement(a,b):
    scaled=a.get_scaled_positions(wrap=False)-b.get_scaled_positions(wrap=False)
    mic,_=find_mic(EMAIL_REDACTED,b.cell,pbc=True)
    # Center after resolving nearest periodic images, then evaluate in the original lattice.
    _,dist=find_mic(mic-mic.mean(axis=0),b.cell,pbc=True)
    return dict(rmsd_A=float(np.sqrt(np.mean(dist**2))),max_displacement_A=float(dist.max()))


def load_original(row):
    p=ROOT/"structures/original"/row["structure_id"]/"input.cif"
    if sha(p)!=row["cif_sha256"]:
        raise ValueError("Frozen CIF checksum mismatch")
    a=as_atoms(p)
    if state_sha(a)!=row["state_sha256"]:
        raise ValueError("Frozen numerical geometry checksum mismatch")
    return p,a


def calculator(arm,lock):
    r=lock[arm]
    if arm=="nequip_s":
        c,d=make_nequip(r["path"],r["sha256"],"S")
    else:
        c,d=make_matter(r["path"],r["sha256"],"cuda:0")
    return c,d


def sample_check(monitor=None):
    if monitor:
        monitor.check()
    if psutil.virtual_memory().available<16*2**30:
        raise RuntimeError("Host available memory below 16 GiB")
    

def sp(row,c,arm,gpu,monitor):
    t0,c0=time.perf_counter(),time.process_time()
    case=ROOT/"single_point"/DIRS[arm]/row["structure_id"]
    case.mkdir(parents=True)
    orig,a=load_original(row)
    shutil.copyfile(orig,case/"input.cif")
    if sha(case/"input.cif")!=row["cif_sha256"]:
        raise ValueError("Backend input copy changed")
    prep=time.perf_counter()-t0
    alloc(gpu,reset=True)
    start=time.time()
    try:
        sample_check(monitor)
        result=finite_efs(a,c,gpu,True)
        row_result=dict(status="PASS",**result)
    except Exception as exc:
        row_result=dict(status="FAIL",error=repr(exc),traceback=traceback.format_exc())
    row_result.update(**alloc(gpu),input_sha256=row["cif_sha256"],cpu_prep_wall_s=prep,
                      wall_total_s=time.perf_counter()-t0,process_cpu_s=time.process_time()-c0,
                      start_epoch=start,end_epoch=time.time())
    write_json(case/"result.json",row_result)
    return row_result


def relax(row,c,arm,mode,gpu,plan,monitor,skip=None):
    t0,c0,ts=time.perf_counter(),time.process_time(),time.time()
    case=ROOT/"relaxation"/DIRS[arm]/row["structure_id"]/mode
    case.mkdir(parents=True)
    if skip:
        q=dict(status="SKIPPED",reason=skip,steps=0,codes=["E"],wall_total_s=0.,process_cpu_s=0.,
               input_sha256=row["cif_sha256"],state_sha256=row["state_sha256"])
        write_json(case/"result.json",q)
        return q
    _,a=load_original(row)
    initial=a.copy()
    c.reset()
    a.calc=c
    bounds=plan["guard"]
    gate=plan["optimizer"]
    diag=plan["diagnostics"]
    old_ef=None
    final=None
    prev=None
    safe=None
    flags=set()
    hard_flags=[]
    diag_peak_f=0.;diag_peak_s=0.
    efs_gpu=0.; efs_wall=0.
    efs_count=0
    step=0
    reason=None
    opt=None
    status="STEP_CAP"
    initial_geom=None
    endpoint=None
    alloc(gpu,reset=True)
    prep=time.perf_counter()-t0
    try:
        initial_geom=geom_state(a,bounds)
        safe=a.copy()
        b=FrechetCellFilter(a,exp_cell_factor=len(a),scalar_pressure=0.) if mode=="cell" else a
        opt=FIRE(b,logfile=None,dt=gate["dt"],maxstep=gate["maxstep"])
        with (case/"steps.jsonl").open("x",buffering=1) as trace:
            for step in range(gate["steps"]+1):
                sample_check(monitor)
                cur=geom_state(a,bounds,initial_geom)
                safe=a.copy()
                result=finite_efs(a,c,gpu,False)
                final=result
                efs_wall+=result["wall_s"]
                efs_gpu+=result.get("cuda_event_s") or 0.
                efs_count+=1
                if old_ef is None:
                    old_ef=result
                e_delta=result["energy_per_atom_eV"]-old_ef["energy_per_atom_eV"]
                if e_delta>diag["energy_increase_eV_atom"] or abs(e_delta)>diag["energy_excursion_eV_atom"]:
                    flags.add("H")
                force,stress=result["max_force_eV_A"],result["max_abs_stress_GPa"]
                diag_peak_f=max(diag_peak_f,force)
                diag_peak_s=max(diag_peak_s,stress)
                if force>diag["force_eV_A"] or stress>diag["stress_GPa"]:
                    flags.add("I")
                trace.write(json.dumps(dict(step=step,cell_A=a.cell.array.tolist(),
                                positions_A=a.positions.tolist(),**result,
                                min_periodic_distance_A=cur["min_periodic_distance_A"],
                                volume_A3=cur["volume_A3"]),allow_nan=False)+"\n")
                endpoint=cur
                if force<=gate["fmax_eV_A"] and (mode=="fixed" or stress<=gate["max_abs_stress_GPa"]):
                    status="CONVERGED_INITIAL" if step==0 else "CONVERGED"
                    break
                if step<gate["steps"]:
                    opt.step()
                    opt.nsteps+=1
    except GeometryGuard as exc:
        status="GEOMETRY_GUARD"
        hard_flags=exc.codes
        flags.update(exc.codes)
        reason=str(exc)
        write_json(case/"guard.json",dict(codes=exc.codes,measurements=exc.metrics,attempted_step=step))
        np.savez(case/"guard_state.npz",elements=a.numbers,positions=a.positions,cell=a.cell.array,pbc=a.pbc)
    except Exception as exc:
        status="FAIL"
        flags.add("I")
        reason=repr(exc)
        (case/"exception.log").write_text(traceback.format_exc())
    finally:
        if opt is not None:
            opt.close()
    if status not in ("CONVERGED_INITIAL","CONVERGED"):
        flags.add("E")
        if reason is None:
            reason="150-step cap reached"
    displacement={}
    if safe is not None and final is not None and state_sha(safe)==final["state_sha256"]:
        s=AseAtomsAdaptor.get_structure(safe)
        write_json(case/"after.json",s.as_dict())
        s.to(filename=str(case/"after.cif"))
        displacement=movement(safe,initial)
        before_c=np.asarray(initial_geom["coordination"])
        after_c=np.asarray(endpoint["coordination"])
        disp=displacement["max_displacement_A"]
        share=float(np.any(before_c!=after_c,axis=1).mean())
        displacement["coordination_changed_fraction"]=share
        if disp>diag["displacement_A"]:
            flags.add("F")
        if share>diag["changed_coordination_atom_fraction"]:
            flags.add("G")
    q=dict(status=status,reason=reason,steps=step,codes=sorted(flags),hard_codes=hard_flags,
           geometry=endpoint,displacement=displacement,initial=old_ef,final=final,
           input_sha256=row["cif_sha256"],state_sha256=row["state_sha256"],
           start_epoch=ts,end_epoch=time.time(), wall_total_s=time.perf_counter()-t0,
           cpu_prep_wall_s=prep,process_cpu_s=time.process_time()-c0,
           efs_wall_s=efs_wall,efs_cuda_s=efs_gpu if gpu else None,efs_count=efs_count,
           peak_path_F_eV_A=diag_peak_f,peak_path_abs_stress_GPa=diag_peak_s,**alloc(gpu))
    write_json(case/"result.json",q)
    return q


def run(arm,stage,index,count,monitor=None):
    gpu=arm!="nequip_s"
    rows=load(ROOT/"sampling/manifest.json")
    assert len(rows)==64==len({x["structure_id"] for x in rows})
    plan=policy()
    lock=load(ROOT/"audit/model_lock.json")
    t_load=time.perf_counter()
    c,identity=calculator(arm,lock)
    write_json(ROOT/f"audit/identity_{arm}_{stage}_{index}.json",dict(**identity,model_load_s=time.perf_counter()-t_load))
    for i,row in enumerate(rows[index::count]):
        sample_check(monitor)
        key=row["structure_id"]
        if stage in ("all","single"):
            single=sp(row,c,arm,gpu,monitor)
        else:
            single=load(ROOT/"single_point"/DIRS[arm]/key/"result.json")
        if stage in ("all","relax"):
            fixed=relax(row,c,arm,"fixed",gpu,plan,monitor,skip="SINGLE_POINT_FAIL" if single["status"]!="PASS" else None)
            skip="FIXED_HARD_GEOMETRY:"+",".join(fixed.get("hard_codes",[])) if fixed.get("hard_codes") else None
            if single["status"]!="PASS":
                skip="SINGLE_POINT_FAIL"
            cell=relax(row,c,arm,"cell",gpu,plan,monitor,skip=skip)
            print(arm,index,i,key,fixed["status"],fixed["steps"],cell["status"],cell["steps"],flush=True)
        else:
            print(arm,index,i,key,single["status"],flush=True)
    del c
    if not gpu:
        assert not torch.cuda.is_initialized()
    else:
        release_cuda()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--gpu",action="store_true")
    p.add_argument("--arm",choices=DIRS)
    p.add_argument("--stage",choices=("all","single","relax"),default="all")
    p.add_argument("--index",type=int,default=0)
    p.add_argument("--shards",type=int,default=1)
    args=p.parse_args()
    torch.set_num_threads(1)
    if args.gpu:
        assert args.arm in ("1m","5m")
        write_json(ROOT/f"audit/{args.arm}_gpu_preflight.json",isolate_visibility(torch,policy()))
        with Monitor(policy(),ROOT/"performance"/f"{args.arm}_gpu_monitor.jsonl") as m:
            run(args.arm,args.stage,0,1,m)
            m.check()
    else:
        assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
        run("nequip_s",args.stage,args.index,args.shards)
    write_json(ROOT/f"audit/status_{args.arm or 'nequip_s'}_{args.stage}_{args.index}.json",{"status":"COMPLETE"})


if __name__=="__main__":
    main()
