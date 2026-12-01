"""Stage 2 baseline, fixed-budget perturbation, HVP probes and Lanczos escape."""
from collections import Counter
import time

import numpy as np
from scipy.optimize import fmin_l_bfgs_b

from common8 import P7,SPEC,projected_gradient,read_json,seed_for
from hvp8 import BranchError,Face,confirm,lance
from optimizer import GeometryGuard

EPS=np.finfo(float).eps
S=SPEC["search"]
C=SPEC["direction"]
FLOOR=read_json(P7/"calibration/threshold_lock.json")["fit"]


def limits():
    out=dict(FLOOR)
    out["ratio_floor"]=float(np.clip(.6*FLOOR["ratio_floor"],.25,.55))
    return out


def baseline(ctx,kind,record=False,start=None,remaining=None):
    counts=Counter();steps=[];f_events=[]
    native=kind=="B0"
    initial=ctx.x0 if start is None else start
    opt=ctx.settings.copy()
    if remaining:
        opt["maxfun"]=remaining["maxfun"]
        opt["maxiter"]=remaining["maxiter"]
    last=np.asarray(initial).copy();cache={}
    def fun(x):
        if native:
            f=ctx.value(x)
            counts["F_native_scalar"]+=1
            if record:
                f_events.append(float(f))
            return f
        f,g=ctx.model.analytic(x)
        counts["F_analytic"]+=1
        counts["G_analytic"]+=1
        if record:
            f_events.append(float(f))
            cache["f"]=float(f)
            cache["g"]=float(np.linalg.norm(g))
        return f,g
    def callback(x):
        nonlocal last
        if record:
            p=x-last
            q=float(np.linalg.norm(p))
            steps.append({"x":x.tolist(),"step_l2":q,"direction":(p/q).tolist() if q else p.tolist(),
                          "f_eval":sum(counts[k] for k in ("F_native_scalar","F_analytic")),
                          "last_f":cache.get("f"),"grad_norm":cache.get("g")})
        last=x.copy()
    y,f,info=fmin_l_bfgs_b(fun,initial,approx_grad=native,callback=callback if record else None,**opt)
    if native:
        assert counts["F_native_scalar"]%(len(initial)+1)==0
        counts["G_native"]+=counts["F_native_scalar"]//(len(initial)+1)
    assert counts["F_native_scalar"]+counts["F_analytic"]==info["funcalls"]
    return {"x":y,"f":float(f),"nit":int(info["nit"]),"converged":info["warnflag"]==0,
            "task":info["task"],"counts":dict(counts),"trace":steps,"f_trace":f_events}


def counted_value(ctx,x,counts):
    counts["F_native_scalar"]+=1
    return ctx.value(x)


def perturb_direction(arm,face,rng,counts,subtype="random"):
    if arm=="B2":
        if subtype=="gradient":
            q=-face.base_gradient()
            n=np.linalg.norm(q)
            return (q/n if n>0 else None),None,{"type":"gradient_direction"}
        q=rng.normal(size=face.dim);q/=np.linalg.norm(q)
        neg={"type":subtype}
        return q,None,neg
    if arm=="B3":
        vals=[]
        for idx in range(C["B3_directions"]):
            u=(rng.integers(0,2,size=face.dim)*2.-1)
            u=u/np.linalg.norm(u)
            q=confirm(face,u)
            vals.append(q|{"u":u.tolist()})
        best=min(vals,key=lambda z:z["curvature"])
        return (np.asarray(best["u"]) if best["negative"] else None),best,{"type":"three_HVP_directions","tested":vals}
    q=lance(face.product,face.dim,rng)
    stats=confirm(face,q["direction"])
    counts["lanczos_iterations"]+=q["iterations"]
    return (q["direction"] if stats["negative"] else None),stats,{"type":"lanczos","tested":q}


def allow_geometry(y,g,pre):
    if y["ratio"]+1e-10<min(g.limits["ratio_floor"],pre["ratio"]):
        return "CONTACT_FLOOR"
    for k in ("bond_norm","angle_norm"):
        if y[k]>max(g.limits[k],pre[k])+1e-10:
            return "GEOMETRY_"+k.upper()
    return None


def choose_candidate(ctx,face,guard,x,f0,pre,u,curvature,counts,search="backtrack",protect=False,random=False):
    entries=[]; viable=[]
    g=face.base_gradient()
    for sign in (-1,1):
        d=face.ray(u*sign)
        r=min(S["fixed_radius"],.8*face.radius(d))
        if r<1e-8:
            entries.append({"sign":sign,"status":"NO_FEASIBLE_RADIUS","radius":r})
            continue
        q=0. if curvature is None else curvature["curvature"]
        slope=float(g@(u*sign))
        if search=="fixed":
            radii=[r]
        elif search=="grid":
            radii=[r/4,r/2,3*r/4,r]
        elif search=="model":
            trial_radius=[r/4,r/2,3*r/4,r]
            radii=sorted(trial_radius,key=lambda a:slope*a+.5*q*a*a)
        else:
            radii=[r/2**i for i in range(S["backtrack_max"])]
        for alpha in radii:
            y=x+alpha*d
            e={"sign":sign,"radius":float(alpha),"x":y.tolist(),"prediction_delta":float(slope*alpha+.5*q*alpha**2)}
            why=None
            if np.any(y<ctx.lo) or np.any(y>ctx.hi) or not np.isfinite(y).all():
                why="BOX"
            elif protect and not face.safe(y):
                why="NONSMOOTH_SEGMENT"
            if why is not None:
                entries.append(e|{"status":why});continue
            fy=counted_value(ctx,y,counts)
            if not np.isfinite(fy):
                entries.append(e|{"status":"NONFINITE_F"});continue
            try:
                geometry=guard.measure(y)
                why=allow_geometry(geometry,guard,pre)
            except (ValueError,np.linalg.LinAlgError):
                why="NONFINITE_GEOMETRY";geometry=None
            e|={"F":fy,"actual_delta":float(fy-f0),"geometry":geometry}
            if not why and not random and fy>=f0+S["armijo_negative_fraction"]*min(0.,q)*alpha**2:
                why="NO_SUFFICIENT_DESCENT"
            if why:
                entries.append(e|{"status":why})
            else:
                entries.append(e|{"status":"ELIGIBLE"})
                viable.append((fy,y,e))
                if search!="grid":
                    break
    if not viable:
        return None,None,entries
    best=min(viable,key=lambda z:(z[0],z[2]["sign"],z[2]["radius"]))
    return best[1],best[2],entries


def best_of_simple(ctx,face,guard,x,f0,pre,rng,counts,k):
    winners=[];trial=[]
    # Static scalar scout, no continuation per direction; one common continuation.
    for i in range(k):
        q=rng.normal(size=face.dim);q/=np.linalg.norm(q)
        a,b,rows=choose_candidate(ctx,face,guard,x,f0,pre,q,None,counts,search="fixed",random=True,protect=True)
        trial.extend([u|{"scout":i} for u in rows])
        if a is not None:
            winners.append((a,b))
    if not winners:
        return None,None,trial
    x1,best=min(winners,key=lambda e:e[1]["F"])
    return x1,best,trial


def escape(ctx,b1,arm,ident,rep=0,record=False,search="backtrack",subtype="random",scout=1):
    cap=ctx.settings
    counts=Counter(b1["counts"])
    used=counts["F_analytic"]+counts["F_native_scalar"]
    original=np.asarray(b1["x"])
    f0=counted_value(ctx,original,counts)
    x=original;f=f0
    stamp=time.perf_counter()
    logs={"hvp_log":[] if record else None,"trials":[],"direction":None,"restart":None}
    reason=None;accepted=False
    guard=GeometryGuard(ctx,limits())
    try:
        good=guard.measure(x)
        face=Face(ctx,x,counts=counts,trace=logs["hvp_log"])
        if not face.dim:
            reason="NO_FREE_FACE"
        else:
            rng=np.random.default_rng(seed_for(f"{ident}:{rep}:term_probe"))
            counts["triggers"]+=1
            if scout>1:
                y,proposal,logs["trials"]=best_of_simple(ctx,face,guard,x,f0,good,rng,counts,scout)
                logs["direction"]={"type":"budgeted_random_scout","k":scout}
            else:
                t=time.perf_counter()
                vector,curv,dirs=perturb_direction("B4" if arm=="B5" else arm,face,rng,counts,subtype=subtype)
                logs["direction"]=dirs
                logs["rayleigh"]=curv
                logs["detection_s"]=time.perf_counter()-t
                if vector is None:
                    reason="NO_CERTIFIED_NEGATIVE"
                    y=None
                else:
                    y,proposal,logs["trials"]=choose_candidate(ctx,face,guard,x,f0,good,vector,curv,counts,
                                                              search=search,protect=(arm!="B2"),random=arm=="B2")
            if not reason and y is None:
                reason="NO_SAFE_TRIAL"
            if y is not None:
                allowance={"maxfun":cap["maxfun"]-counts["F_analytic"]-counts["F_native_scalar"],
                           "maxiter":cap["maxiter"]-b1["nit"]}
                if min(allowance.values())<=1:
                    reason="ORIGINAL_SOLVER_BUDGET"
                else:
                    counts["restart"]+=1
                    next_run=baseline(ctx,"B1",record=record,start=y,remaining=allowance)
                    counts.update(next_run["counts"])
                    end=next_run["x"]
                    f1=counted_value(ctx,end,counts)
                    geo=guard.measure(end)
                    if (not next_run["converged"] or f1>=f0-S["min_improvement"]*max(1.,abs(f0))
                        or allow_geometry(geo,guard,good) or
                        geo["d_min_A"]<good["d_min_A"]-max(.03,.05*good["d_min_A"])):
                        reason="RESTART_DID_NOT_IMPROVE_SAFE_TERMINAL"
                    else:
                        reason="ACCEPTED_ESCAPE"
                        accepted=True;x=end;f=f1
                    logs["restart"]=next_run
                    logs["proposal"]=proposal
    except BranchError as exc:
        reason="UNVERIFIED_NATIVE_BRANCH"
        logs["branch_exception"]=str(exc)
    except (ValueError,np.linalg.LinAlgError,FloatingPointError) as exc:
        reason="INVALID_CONTEXT"
        logs["geo_exception"]=str(exc)
    elapsed=time.perf_counter()-stamp
    counts["accepted_escape"]+=int(accepted)
    rest=logs["restart"]
    return {"x":x,"f":f,"reason":reason,"accepted":accepted,
            "converged":rest["converged"] if accepted else b1["converged"],
            "task":rest["task"] if accepted else b1["task"],
            "nit":b1["nit"]+(rest["nit"] if rest else 0),"counts":dict(counts),
            "escape_s":elapsed,"detection_s":logs.get("detection_s",None),
            "trace":logs,"base_f":f0,"base_x":original}


def save_root_study():
    from common8 import P8, context_file,csvout,jsonl,sources,write_json,serial
    import gzip,json
    case="mp-998786"
    item=next(r for r in jsonl(context_file("p6_48")) if r["id"]==case)
    from common8 import Stage2
    cx=Stage2(item["input"],sources()[case]["SLICES"])
    b1=baseline(cx,"B1")
    native=baseline(cx,"B0")
    records=[]
    with gzip.open(P8/"root_cause/escape_trials.jsonl.gz","xt") as f:
        def run(arm,rep,tag,mode="backtrack",scout=1):
            t=time.perf_counter()
            r=escape(cx,b1,arm,case,rep,record=True,search=mode,subtype=tag,scout=scout)
            wall=time.perf_counter()-t
            diag=cx.exact_diagnostics(r["x"])
            success=(r["converged"] and diag["value"]<=1.01*native["f"] and
                     diag["minimum_periodic_A"]>=cx.exact_diagnostics(native["x"])["minimum_periodic_A"]-.03)
            records.append({"arm":arm,"rep":rep,"tag":tag,"mode":mode,"scout":scout,"f_end":diag["value"],
                        "periodic_A":diag["minimum_periodic_A"],"success":success,"status":r["reason"],"wall_s":wall,
                        "F":r["counts"].get("F_analytic",0)+r["counts"].get("F_native_scalar",0),
                        "G":r["counts"].get("G_analytic",0),"HVP":r["counts"].get("HVP",0),
                        "restarts":r["counts"].get("restart",0)})
            f.write(json.dumps({"record":records[-1],"details":r},allow_nan=False,default=serial)+"\n")
        for i in range(S["repetitions_root"]):
            for arm,tag,scout in (("B2","random",1),("B2","fixed_seed_reproducible",1),
                                   ("B2","random_workmatched",16),("B3","HVP_probe",1),("B4","lanczos",1)):
                run(arm,0 if tag=="fixed_seed_reproducible" else i,tag,scout=scout)
        run("B2",0,"gradient")
        for m in ("fixed","backtrack","model","grid"):
            run("B4",0,"stepsize_policy",mode=m)
    csvout(P8/"root_cause/escape_trials.csv",records)

if __name__=="__main__":
    save_root_study()

