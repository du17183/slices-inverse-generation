"""Read frozen native optimizer inputs and run same-start CPU ablations."""
import argparse
import contextlib
import gzip
import hashlib
import io
import json
from collections import Counter
import multiprocessing as mp
import os
from pathlib import Path
import resource
import time
import traceback

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from scipy.optimize import fmin_l_bfgs_b
from scipy.optimize._differentiable_functions import ScalarFunction
from slices.core import SLICES

from geometry import GeometryObjective, TorchGeometry
from profile_stage2 import ARCHIVE, ROOT, CONFIG, write_row, load_rows

SCIPY_GRAD = ScalarFunction._update_grad
SCIPY_INIT = ScalarFunction.__init__
GRAD = None
TENSORS = None
REFS = None
NATIVE = None


def cpu_gradient(self):
    if GRAD is None or self.g_updated:
        return SCIPY_GRAD(self)
    t = time.perf_counter()
    try:
        return SCIPY_GRAD(self)
    finally:
        GRAD["grad_n"] += 1
        GRAD["grad_wrapper_s"] += time.perf_counter()-t


def init():
    global TENSORS,NATIVE,REFS
    import torch
    torch.set_num_threads(1)
    TENSORS = torch
    NATIVE = SLICES(graph_method="econnn",relax_model="none")
    REFS = {r["id"]:r for r in load_rows(ARCHIVE/"cohort.jsonl")}
    ScalarFunction._update_grad = cpu_gradient


def arguments(saved):
    args = saved["kwargs"]["args"]
    arrs = {2,5,6,15,20}
    return tuple(np.asarray(value) if i in arrs else value for i,value in enumerate(args))


def vector_stats(actual, expected):
    difference = actual-expected
    gain = np.linalg.norm(actual)*np.linalg.norm(expected)
    return (float(np.abs(difference).mean()), float(np.abs(difference).max()),
            float(np.linalg.norm(difference)/max(1.,np.linalg.norm(expected))),
            float(np.dot(actual,expected)/gain) if gain>1e-24 else 1.)


def gradient_check(sample):
    ident,saved=sample["id"],sample["input"]
    args=arguments(saved)
    rng=np.random.default_rng(int(ident.split("-")[-1])+CONFIG["seed"])
    x0=np.asarray(saved["start"])
    end=np.asarray(saved["end"])
    limits=np.asarray(saved["kwargs"]["bounds"])
    lo,hi=limits.T
    width=hi-lo
    x0_clipped=np.clip(x0,lo,hi)
    mid=np.clip(x0_clipped +(rng.random(len(x0))-.5)*0.02*width,
                lo+0.001*width, hi-0.001*width)
    points={"initial":x0_clipped,"near_initial_interior":mid,
            "interior_random":lo+(0.15+0.7*rng.random(len(x0)))*width,
            "near_native_endpoint":np.clip(end,lo+0.001*width,hi-0.001*width)}
    m=GeometryObjective(args)
    ad=TorchGeometry(m,TENSORS)
    gates=CONFIG["jac_gate"]
    rows=[]
    for label,x in points.items():
        base=NATIVE.func(x,*args)
        f_vector=m.vector(x)
        steps=gates["central_step"]*np.maximum(1.,np.abs(x))
        coarse=np.zeros_like(x)
        fine=np.zeros_like(x)
        active=m.branch_signature(x)
        flips_coarse=flips_fine=0
        for i,h in enumerate(steps):
            p=x.copy()
            v=x.copy()
            p[i]+=h
            v[i]-=h
            flips_coarse += (not np.array_equal(active,m.branch_signature(p))
                             or not np.array_equal(active,m.branch_signature(v)))
            coarse[i]=(NATIVE.func(p,*args)-NATIVE.func(v,*args))/(p[i]-v[i])
            p[i]=x[i]+h/10
            v[i]=x[i]-h/10
            flips_fine += (not np.array_equal(active,m.branch_signature(p))
                           or not np.array_equal(active,m.branch_signature(v)))
            fine[i]=(NATIVE.func(p,*args)-NATIVE.func(v,*args))/(p[i]-v[i])
        for name,(f,g) in (("analytic",m.analytic(x)),("autodiff",ad.evaluate(x)),
                           ("mixed",ad.evaluate(x,mixed=True))):
            mae,err,rel,cos=vector_stats(g,fine)
            fd_delta=vector_stats(coarse,fine)[2]
            objective_ok=np.isclose(f,base,atol=gates["objective_atol"],rtol=gates["objective_rtol"])
            vector_ok=np.isclose(f_vector,base,atol=gates["objective_atol"],rtol=gates["objective_rtol"])
            valid=bool(np.isfinite(rel) and objective_ok and vector_ok and rel<=gates["relative_l2_max"]
                       and cos>=gates["cosine_min"])
            status=("NONSMOOTH_REFERENCE" if flips_fine else ("PASS" if valid else "FAIL"))
            rows.append(dict(id=ident,point=label,backend=name,nvar=len(x),objective_reference=base,
                             objective_vectorized=f_vector,objective_candidate=f,objective_abs_error=abs(f-base),
                             fd_coarse_fine_relative_l2=fd_delta,coarse_crossing_coordinates=flips_coarse,
                             fine_crossing_coordinates=flips_fine,gradient_mae=mae,max_absolute_error=err,
                             relative_l2=rel,cosine=cos,status=status,
                             objective_gate=bool(objective_ok and vector_ok)))
    _,sparse=m.sparse_metrics(x0_clipped)
    return rows,{"id":ident,"nvar":len(x0),**sparse}


def endpoint(x,args):
    ndim,order,_,_,_,cyc,inverse,n,paths,spanning,*_,lt,metric_std=args
    mt, cocycle = NATIVE.convert_params(x,ndim,order-1,lt,metric_std)
    periodic = np.concatenate((cyc,cocycle))
    arcs = inverse @ periodic
    pos = NATIVE.get_coordinates(arcs,n,paths,spanning)
    return Structure(np.linalg.cholesky(mt), args[16],pos)


def geom_metrics(struct):
    from itertools import product
    shifts=np.asarray(list(product(range(-2,3),repeat=3)))
    shifts=shifts[np.any(shifts,axis=1)]
    self_image=np.linalg.norm(EMAIL_REDACTED,axis=1).min()
    pair_min=float("inf") if len(struct)==1 else np.min(
        np.where(np.eye(len(struct),dtype=bool),np.inf,struct.distance_matrix))
    return dict(volume_ang3=float(struct.volume),shortest_periodic_ang=float(min(self_image,pair_min)))


def projected_gradient(x,g,lo,hi):
    return float(np.max(np.abs(x-np.clip(x-g,lo,hi))))


def optimize_arm(arm,x0,args,kwargs,m,ad):
    global GRAD
    grad_initial=0.
    started=time.perf_counter()
    cpu=time.process_time()
    counts=Counter()
    iterates=[]
    last={}
    solver_init_s=0.
    scale=np.ones_like(x0)
    opt=dict(kwargs)
    bounds=np.asarray(kwargs["bounds"],dtype=float)
    lo,hi=bounds.T
    if arm=="B5":
        scale=m.diagonal_scale(np.clip(x0,lo,hi))
        opt["bounds"]=list(map(tuple,bounds/scale[:,None]))
        # Sufficient condition for unchanged physical projected gradient.
        opt["pgtol"]=opt["pgtol"]*min(scale.min(),1./scale.max())
    prepare_s=time.perf_counter()-started
    GRAD=Counter()

    def f(y):
        x=y*scale
        toc=time.perf_counter()
        counts["calls"]+=1
        try:
            if arm=="B0":
                return NATIVE.func(x,*args)
            if arm=="B1":
                return m.vector(x)
            if arm in ("B2","B5"):
                value,g=m.analytic(x)
            else:
                value,g=ad.evaluate(x,mixed=(arm=="B4"))
            last.update(x=x,g=g,f=value)
            counts["fg"]+=1
            return value,g*scale
        finally:
            counts["eval_s"]+=time.perf_counter()-toc

    def cb(y):
        x=y*scale
        if "x" in last and np.array_equal(x,last["x"]):
            pg=projected_gradient(x,last["g"],lo,hi)
        else:
            pg=None
        iterates.append({"iteration":len(iterates)+1,"projected_gradient_x":pg,
                         "function_calls":counts["calls"],"cached_f":last.get("f")})
        if arm=="B5" and pg is not None and pg<=kwargs["pgtol"]:
            last["physical_stop"]=True
            raise StopIteration

    opt.update(args=(), fprime=None, approx_grad=arm in ("B0","B1"), callback=cb)
    t=time.perf_counter()
    try:
        y,val,info=fmin_l_bfgs_b(f,x0/scale,**opt)
    finally:
        statistics, GRAD = GRAD, None
    wall=time.perf_counter()-t
    x=y*scale
    scalar_val=NATIVE.func(x,*args)
    pg_final=projected_gradient(x,m.analytic(x)[1],lo,hi)
    assert int(info["funcalls"])==counts["calls"]
    conv=info["warnflag"]==0 or last.get("physical_stop",False)
    if last.get("physical_stop"):
        assert pg_final<=kwargs["pgtol"]+1e-12
    return x, {"status":"FINISHED","solver_converged":bool(conv),"nit":int(info["nit"]),
               "optimizer_task":str(info["task"]),"physical_callback_stop":last.get("physical_stop",False),
               "f_eval":counts["calls"],"g_eval":statistics["grad_n"],"fg_eval":counts["fg"],
               "objective_eval_s":counts["eval_s"],"gradient_wrapper_s":statistics["grad_wrapper_s"],
               "optimizer_wall_s":wall,"optimizer_preparation_s":prepare_s,
               "optimizer_cpu_s":time.process_time()-cpu,"reported_objective":float(val),
               "native_recomputed_objective":float(scalar_val),"x_projected_gradient":pg_final,
               "scale_min":float(scale.min()),"scale_max":float(scale.max())},iterates


def run_paired(sample):
    ident,saved=sample["id"],sample["input"]
    args=arguments(saved)
    kwargs=saved["kwargs"]
    x0=np.asarray(saved["start"])
    native0=Structure.from_dict(saved["stage2"])
    reference=Structure.from_str(REFS[ident]["ref_cif"],fmt="cif",primitive=False)
    matcher=StructureMatcher(ltol=0.2,stol=0.3,angle_tol=5)
    t=time.perf_counter()
    m=GeometryObjective(args)
    prepare=(time.perf_counter()-t)
    t=time.perf_counter()
    ad=TorchGeometry(m,TENSORS)
    tensor_prepare=(time.perf_counter()-t)
    baseline=geom_metrics(native0)
    states=[]
    traces=[]
    arms=["B0","B1","B2","B3","B4","B5"]
    rotation=int(hashlib.sha256(ident.encode()).hexdigest()[-6:],16)%len(arms)
    arms=arms[rotation:]+arms[:rotation]
    for position,arm in enumerate(arms):
        try:
            x,row,iters=optimize_arm(arm,x0,args,kwargs,m,ad)
            t=time.perf_counter()
            final=endpoint(x,args)
            end_time=time.perf_counter()-t
            diagnostics=geom_metrics(final)
            offset=np.linalg.norm(x-np.asarray(saved["end"]))
            row.update(diagnostics, endpoint_matches_native=bool(matcher.fit(native0,final)),
                       endpoint_matches_reference=bool(matcher.fit(reference,final)),
                       x_l2_diff_to_native=float(offset),
                       endpoint_rebuild_s=end_time, baseline_volume_ang3=baseline["volume_ang3"],
                       stage2_measured_solver_handoff_s=row["optimizer_wall_s"]+row["optimizer_preparation_s"]+
                       end_time+(prepare if arm!="B0" else 0.)+(tensor_prepare if arm in ("B3","B4") else 0.),
                       native_cpu_wall_s_from_profile=sample["original_stage2_s"],
                       endpoint=final.as_dict())
            traces+= [dict(id=ident,arm=arm,**v) for v in iters]
        except Exception:
            row={"status":"FAILED","traceback":traceback.format_exc()}
        row.update(id=ident,n_atoms=len(native0),nvar=len(x0),system=REFS[ident]["system"],
                   execution_position=position,arm=arm,worker_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        states.append(row)
    return states,traces


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["gradient","optimize"])
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--workers",type=int,default=4)
    opts=parser.parse_args()
    source=ROOT/"profiling"
    folder=ROOT/("gradients" if opts.mode=="gradient" else "optimization")
    if opts.smoke:
        source=source/"smoke"
        folder=folder/"smoke"
        folder.mkdir()
    with gzip.open(source/"solver_inputs.jsonl.gz","rt") as f:
        snap=[json.loads(line) for line in f]
    sizes={r["id"]:r["stage2_s"] for r in load_rows(source/"baseline_raw.jsonl") if "stage2_s" in r}
    for row in snap:
        row["original_stage2_s"]=sizes[row["id"]]
    if not opts.smoke:
        assert len(snap)==CONFIG["prototype_n"]
    if opts.mode=="optimize" and not opts.smoke:
        gate=list(load_rows(ROOT/"gradients/gradient_raw.jsonl"))
        assert {r["id"] for r in gate}=={r["id"] for r in snap}
        if any(r["status"]=="FAIL" or not r["objective_gate"] for r in gate):
            raise SystemExit("STOP, gradient or objective consistency can not be established")
    init()
    t=time.perf_counter()
    with mp.get_context("fork").Pool(opts.workers) as pool, \
            (folder/(opts.mode+"_raw.jsonl")).open("x") as a, \
            (folder/(opts.mode+"_details.jsonl")).open("x") as b:
        function=gradient_check if opts.mode=="gradient" else run_paired
        for k,(data,details) in enumerate(pool.imap(function,snap,chunksize=1),1):
            for r in data:
                write_row(a,r)
            write_row(b,details)
            if k%8==0 or opts.smoke or k==len(snap):
                print(k,round(time.perf_counter()-t,2),flush=True)


if __name__=="__main__":
    main()

