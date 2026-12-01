"""Reproduce P6's counterexample before constructing any protection mechanism."""
import contextlib
import gzip
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import fmin_l_bfgs_b, _lbfgsb
from scipy.optimize._differentiable_functions import ScalarFunction

from p7_common import (ROOT,P6,Stage2,bounded_three_point,datahash,delta_metrics,
                       jsonl,read_json,segment_crosses_quadratic,write_json,serial,projected_gradient)


def capture(ctx, variant, epsilon=None, ref_step=3e-6):
    log={"objective_calls":[],"gradient_calls":[],"accepted_steps":[],"scipy_tasks":[]}
    originals=(_lbfgsb.setulb,ScalarFunction._update_grad)
    old=np.array(ctx.x0)
    reason="initial"
    last=None
    group=[]
    use_fd=variant in ("A0","vector_fd")

    def plain(x):
        value=ctx.model.vector(x) if variant=="vector_fd" else ctx.value(x)
        log["objective_calls"].append({"x":x.tolist(),"f":value,"kind":reason})
        return value

    def combined(x):
        nonlocal reason
        reason="base"
        if variant=="A2":
            f=plain(x); reason="independent_fd"
            g=bounded_three_point(plain,x,ctx.lo,ctx.hi,ref_step,base=f)
            reason="base"
        else:
            f,g=ctx.model.analytic(x)
            if variant=="analytic_native_value":
                f=ctx.value(x)
            log["objective_calls"].append({"x":x.tolist(),"f":float(f),"kind":"analytic_fg"})
        return f,g

    def observe_grad(sf):
        nonlocal reason,last
        if sf.g_updated:
            return originals[1](sf)
        n=len(log["objective_calls"])
        reason="native_fd" if use_fd else "scipy_receiving_g"
        try:
            out=originals[1](sf)
        finally:
            reason="base"
        y=np.asarray(sf.x)
        g=np.asarray(sf.g)
        last={"x":y.tolist(),"g":g.tolist(),"value":float(sf.f),
              "raw_norm":float(np.linalg.norm(g)),
              "projected_norm_inf":projected_gradient(y,g,ctx.lo,ctx.hi),
              "calls_during_grad_callback":len(log["objective_calls"])-n}
        log["gradient_calls"].append(last)
        return out

    def observe_native(*a):
        originals[0](*a)
        task=[int(k) for k in a[11]]
        ls=[int(k) for k in a[-1]]
        point={"task":task,"line_search_task":ls}
        if task[0] in (1,3,4,5,6,7,8):
            point["x"]=a[1].tolist()
            point["f_current_workarray"]=float(a[5])
        log["scipy_tasks"].append(point)

    def cb(x):
        nonlocal old
        d=ctx.exact_diagnostics(x)
        assert last is not None and np.array_equal(x,last["x"])
        log["accepted_steps"].append({"x":x.tolist(),"iteration":len(log["accepted_steps"])+1,
              "step_l2_native_units":float(np.linalg.norm(x-old)),
              "lbfgsb_state":log["scipy_tasks"][-1]["task"],"evaluations":len(log["objective_calls"]),
              "trial_gradient":last["g"],"trial_gradient_norm":last["raw_norm"],
              **d})
        old=x.copy()

    init=ctx.exact_diagnostics(ctx.x0)
    opt=dict(ctx.settings,callback=cb,approx_grad=use_fd)
    if epsilon is not None:
        opt["epsilon"]=epsilon
    _lbfgsb.setulb=observe_native
    ScalarFunction._update_grad=observe_grad
    start=time.perf_counter()
    try:
        x,v,info=fmin_l_bfgs_b(plain if use_fd else combined,ctx.x0,**opt)
    finally:
        _lbfgsb.setulb,ScalarFunction._update_grad=originals
    wall=time.perf_counter()-start
    end=ctx.exact_diagnostics(x)
    phys=ctx.structure(x)
    m=ctx.model
    def rep(x):
        return (EMAIL_REDACTED(x)[m.k:].reshape(-1,3))@m.scaled
    y0=rep(ctx.x0)
    s0=(np.linalg.norm(y0,axis=1)<m.cut)
    fg_cross=fg_states=seg_cross=0
    accepted_segs=0
    trial=[q["x"] for q in log["gradient_calls"]]
    for xg in trial:
        y=rep(xg)
        fg_states+=1
        fg_cross+=bool(np.any((np.linalg.norm(y,axis=1)<m.cut)!=s0))
        seg_cross+=bool(np.any(segment_crosses_quadratic(y0,y,m.cut)))
    run=[ctx.x0]+[np.asarray(z["x"]) for z in log["accepted_steps"]]
    for prev,curr in zip(run,run[1:]):
        accepted_segs+=bool(np.any(segment_crosses_quadratic(rep(prev),rep(curr),m.cut)))
    return {"variant":variant,"solver_x":x.tolist(),"initial_native":init,
            "initial_solver_f":log["objective_calls"][0]["f"],
            "final_native":end,"raw_solver_reported_f":float(v),"warnflag":int(info["warnflag"]),
            "task":info["task"],"nit":int(info["nit"]),"scipy_funcalls":int(info["funcalls"]),
            "scipy_grad_calls":len(log["gradient_calls"]),
            "actual_objective_calls":len(log["objective_calls"]),
            "probing_wall_s":wall,"FG_points":fg_states,"FG_active_set_diff_from_initial":fg_cross,
            "initial_to_trial_cutoff_segments":seg_cross,"accepted_cutoff_crossings":accepted_segs,
            "endpoint":phys.as_dict(),"trace":log}


def cutoff(ctx):
    """Locate what actually flips at the two original P6 diagnostics and bracket it."""
    m=ctx.model
    end=np.asarray(ctx.data["end"])
    w=ctx.hi-ctx.lo
    start=ctx.x0
    left=np.clip(end,ctx.lo+.001*w,ctx.hi-.001*w)
    def vector(x):
        mt,arc,coords=ctx.raw_geometry(x)
        actual=(coords[m.pairs[:,0]]-coords[m.pairs[:,1]])@m.scaled
        val=(arc@mt*arc).sum(1)
        return actual,val
    rows=[]
    for name,x in (("initial",start),("near_native_endpoint",left)):
        y0,g0=vector(x)
        d0=np.linalg.norm(y0,axis=1)
        for j in range(len(x)):
            h=3e-7*max(1.,abs(x[j]))
            minus=x.copy();minus[j]-=h
            plus=x.copy();plus[j]+=h
            ym,gm=vector(minus);yp,gp=vector(plus)
            dm,dp=np.linalg.norm(ym,axis=1),np.linalg.norm(yp,axis=1)
            rs={}
            for kind, r in (("distance_floor",np.full_like(dm,1e-8)),("lj_cutoff",m.cut)):
                flips=np.flatnonzero((dm<r)!=(dp<r))
                if len(flips):
                    rs[kind]=[{"pair":m.pairs[i].tolist(),"index":int(i),"radius":float(r[i]),
                                "dminus":float(dm[i]),"d0":float(d0[i]),"dplus":float(dp[i]),
                                "term_jump_if_cutoff":float(4*m.ku*(m.sig[i]/r[i])**12) if kind=="lj_cutoff" else 0.}
                               for i in flips]
            floor3=(gm>1e-10)!=(gp>1e-10)
            if floor3.any():
                rs["covered_dot_floor_dormant_when_kb_zero"]=np.flatnonzero(floor3).tolist()
            if rs:
                rows.append({"point":name,"coordinate":j,"step":h,"f_minus":ctx.value(minus),
                             "f0":ctx.value(x),"f_plus":ctx.value(plus),"flips":rs})
        # Trace pair-local floor/cutoff microprofiles without subtracting a huge global baseline.
        if len(d0):
            i=int(d0.argmin())
            for label,r in (("distance_floor",1e-8),("lj_cutoff",m.cut[i])):
                local=[]
                for factors in (1e-6,1e-9):
                    for p in (1-factors,1.,1+factors):
                        d=r*p; rr=max(d,1e-8)
                        value=4*m.ku*(m.sig[i]/rr)**12 if rr<m.cut[i] else 0.
                        grad=-12*value/rr if 1e-8<d<m.cut[i] else 0.
                        local.append(dict(d=float(d),term=float(value),branch_slope=float(grad)))
                rows.append(dict(point=name,probe=label,pair=m.pairs[i].tolist(),reference_radius=float(r),local=local))
    return rows


def main():
    p=ROOT/"root_cause"
    specs=read_json(ROOT/"sgal/configs/root_cause.json")
    data={row["id"]:row["input"] for row in jsonl(P6/"profiling/solver_inputs.jsonl.gz")}
    case=specs["case"]
    ctx=Stage2(data[case])
    p6={r["arm"]:r for r in jsonl(P6/"optimization/optimize_raw.jsonl") if r["id"]==case}
    rows={}
    for arm in ("A0","A1","A2"):
        results=[]
        for idx in range(specs["repeat"]):
            rr=capture(ctx,arm)
            dst=p/"trajectory_logs"/f"{arm}_{idx+1}.json.gz"
            with gzip.open(dst,"xt") as stream:
                json.dump(rr,stream,allow_nan=False,default=serial)
            slim={k:v for k,v in rr.items() if k not in ("trace","endpoint")}
            slim["initial_gradient"]=rr["trace"]["gradient_calls"][0]["g"]
            slim["trajectory_sha256"]=datahash(rr["trace"])
            slim["status_identity"]=datahash([rr["solver_x"],rr["task"]])
            results.append(slim)
        rows[arm]=results
        print(arm,results[0]["final_native"]["value"],results[0]["final_native"]["minimum_periodic_A"],flush=True)
    reroute={}
    for variant,eps in [("vector_fd",None),("analytic_native_value",None)]+[("A0",x) for x in (1e-9,3e-9,3e-8,1e-7)]:
        rr=capture(ctx,variant,eps)
        key=variant if eps is None else f"native_eps_{eps:.0e}"
        reroute[key]={k:v for k,v in rr.items() if k not in ("trace","endpoint")}
        with gzip.open(p/"trajectory_logs"/f"diagnostic_{key}.json.gz","xt") as stream:
            json.dump(rr,stream,allow_nan=False,default=serial)
    a0,a1,a2=rows["A0"][0],rows["A1"][0],rows["A2"][0]
    same=all(len({r["status_identity"] for r in rs})==1 for rs in rows.values())
    # Verify both the objective and the variable result against the sealed P6 replays.
    old=read_json(P6/"optimization/objective_outlier_diagnostic.json")
    oldx=[v["steps"][-1]["x"] for v in old["variants"]]
    olderr={"A0":float(np.max(np.abs(np.array(a0["solver_x"])-oldx[0]))),
            "A1":float(np.max(np.abs(np.array(a1["solver_x"])-oldx[3])))}
    dif={"A0":a0["final_native"]["value"]-p6["B0"]["native_recomputed_objective"],
         "A1":a1["final_native"]["value"]-p6["B2"]["native_recomputed_objective"]}
    barrier=[{"w":l,"f":ctx.value((1-l)*np.array(a0["solver_x"])+l*np.asarray(a1["solver_x"]))}
             for l in np.linspace(0,1,101)]
    stage=dict(context_sha256=datahash(data[case]),x0_sha256=datahash(ctx.x0),all_repetitions_agree=same,
               p6_x_max_abs_difference=olderr,p6_objective_diff=dif,rows=rows,interventions=reroute,
               initial_A1_vs_A0=delta_metrics(a1["initial_gradient"],a0["initial_gradient"]),
               initial_A1_vs_A2=delta_metrics(a1["initial_gradient"],a2["initial_gradient"]),
               barrier=barrier,go=same and max(olderr.values())<=1e-9 and max(map(abs,dif.values()))<=1e-8)
    write_json(p/"summary.json",stage)
    write_json(p/"cutoff_original_points.json",cutoff(Stage2(data["mp-754178"])))
    assert stage["go"]


if __name__=="__main__":
    main()

