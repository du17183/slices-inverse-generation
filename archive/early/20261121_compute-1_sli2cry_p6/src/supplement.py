"""Summarize extra engineering checks without rerunning generation or force-field targets."""
from collections import Counter, defaultdict
import csv
import gzip
import json

import numpy as np
from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher
from slices.core import SLICES

from geometry import GeometryObjective
from paired_optimize import arguments
from profile_stage2 import ROOT, CONFIG, ARCHIVE, dump, load_rows
from summarize import ds, table


def geometry_components(model,structure):
    # Restore cocycle from the affine map and saved Cartesian cell.
    frac=structure.frac_coords
    transform=(model.s@model.t)[1:]
    z=np.linalg.solve(transform, (frac-(model.s@model.c))[1:])
    diagonal=np.diag(EMAIL_REDACTED.T)
    xdiag=np.array([diagonal[model.groups==j][0] for j in range(model.k)])
    x=np.r_[xdiag,z.ravel()]
    d,z,g=model.unpack(x)
    a=model.c+model.t@z
    v=((a@g)[model.i]*a[model.j]).sum(axis=1)
    err=v-model.target
    rep=model.repulsion(z,False)[0]
    total=model.vector(x)
    return dict(native_objective_rebuilt_from_geometry=total,
                bond_squared_inner_residual_rms=float(np.sqrt(np.mean(err[model.bond]**2))),
                angle_inner_residual_rms=(float(np.sqrt(np.mean(err[~model.bond]**2))) if (~model.bond).any() else None),
                nonbonded_repulsion=rep,affine_cocycle_condition=float(np.linalg.cond(transform)))


def main():
    root=ROOT/"optimization"
    rng=np.random.default_rng(CONFIG["seed"])
    bridge=load_rows(root/"integrated_b0_b2.jsonl")
    assert len(bridge)==48 and all(r["same_x0"] for r in bridge)
    ratio=np.array([r["B0"]["wall_s"]/r["B2"]["wall_s"] for r in bridge])
    b=np.array([r["B0"]["wall_s"] for r in bridge])
    c=np.array([r["B2"]["wall_s"] for r in bridge])
    sampled=rng.integers(0,len(b),(20000,len(b)))
    summary={"full_pipeline":dict(n=len(b),same_x0=sum(r["same_x0"] for r in bridge),
             matcher_same=sum(r["match"] for r in bridge),
             B0_wall=ds(b),B2_wall=ds(c),
             B0_cpu=ds([r["B0"]["cpu_s"] for r in bridge]),
             B2_cpu=ds([r["B2"]["cpu_s"] for r in bridge]),
             wall_speedup=ds(ratio), ratio_of_sum=float(b.sum()/c.sum()),
             median_speedup_ci95=np.quantile(np.median(ratio[sampled],axis=1),[.025,.975]).tolist(),
             median_savings_ci95=np.quantile(np.median((b-c)[sampled],axis=1),[.025,.975]).tolist(),
             total_cpu_savings_ci95=np.quantile((b-c)[sampled].sum(axis=1)/b[sampled].sum(axis=1),[.025,.975]).tolist())}
    table(root/"integrated_b0_b2.csv",[
        {k:v for k,v in r.items() if k not in ("B0","B2")} |
        {f"{arm}_{k}":v for arm in ("B0","B2") for k,v in r[arm].items() if k!="x0"} for r in bridge])
    opts=load_rows(root/"optimize_raw.jsonl")
    arm={r["id"]:r for r in opts if r["arm"]=="B2"}
    init=load_rows(root/"initialization_raw.jsonl")
    assert len(init)==144
    si={}
    for k in ("midpoint","historical_scale","fixed_cocycle_exact_scale"):
        group=[r for r in init if r["initializer"]==k]
        obs=[r for r in group if r["status"]=="FINISHED"]
        for r in obs:
            b=arm[r["id"]]
            r["delta_nit_vs_B2_native_initialization"]=r["nit"]-b["nit"]
            r["delta_opt_wall_vs_B2_native_initialization_s"]=r["optimizer_wall_s"]+r["setup_s"]-b["optimizer_wall_s"]
            r["delta_native_objective_vs_B2_native_initialization"]=r["native_recomputed_objective"]-b["native_recomputed_objective"]
        si[k]=dict(planned=len(group),observed=len(obs),blocked=len(group)-len(obs),
                   changed_start=sum(r["changed_start"] for r in obs),
                   native_matches=sum(r["endpoint_matches_native"] for r in obs),
                   reference_matches=sum(r["endpoint_matches_reference"] for r in obs),
                   B2_native_start_reference_matches=sum(arm[r["id"]]["endpoint_matches_reference"] for r in obs),
                   converged=sum(r["solver_converged"] for r in obs),
                   p50_delta_nit=float(np.median([r["delta_nit_vs_B2_native_initialization"] for r in obs])),
                   p50_delta_wall_s=float(np.median([r["delta_opt_wall_vs_B2_native_initialization_s"] for r in obs])),
                   objective_worse_count=sum(r["delta_native_objective_vs_B2_native_initialization"]>
                       max(1e-6,.01*abs(arm[r["id"]]["native_recomputed_objective"])) for r in obs))
    summary["initializer"]=si
    table(root/"initialization.csv",init)

    g0={r["id"]:r for r in opts if r["arm"]=="B0"}
    with gzip.open(ROOT/"profiling/solver_inputs.jsonl.gz","rt") as f:
        mats={r["id"]:GeometryObjective(arguments(r["input"])) for r in map(json.loads,f)}
    matcher=StructureMatcher(ltol=.2,stol=.3,angle_tol=5)
    components=[]
    for r in opts:
        s=Structure.from_dict(r["endpoint"])
        quality=geometry_components(mats[r["id"]],s)
        b=Structure.from_dict(g0[r["id"]]["endpoint"])
        rms=matcher.get_rms_dist(b,s) if r["endpoint_matches_native"] else None
        components.append({"id":r["id"],"arm":r["arm"],**quality,
                           "objective_relative_rebuild_error":abs(quality["native_objective_rebuilt_from_geometry"]-
                             r["native_recomputed_objective"])/max(1.,abs(r["native_recomputed_objective"])),
                           "structure_matcher_volume_normalized_rms":rms[0] if rms else None,
                           "structure_matcher_volume_normalized_max":rms[1] if rms else None})
    summary["geometry_components"]={
        "number_of_rows":len(components),"rebuild_obj_max_relative":max(r["objective_relative_rebuild_error"] for r in components),
        "unreliable_at_cutoff":[f"{r['id']}:{r['arm']}" for r in components if r["objective_relative_rebuild_error"]>1e-7],
    }
    table(root/"geometry_residuals.csv",components)

    with (ROOT/"profiling/python_line_trace.csv").open() as f:
        points=list(csv.DictReader(f))
    categories=Counter()
    for r in points:
        lineno=int(r["source_line"])
        category=r["category"]
        if 1589<=lineno<=1595:
            category="bond_angle_python_loop_inclusive"
        if 1602<=lineno<=1607:
            category="repulsion_python_loop_inclusive"
        categories[category]+=int(r["trace_ns"])
    summary["tracing_fractions"]={k:v/sum(categories.values()) for k,v in categories.items()}
    with (ROOT/"profiling/microbench_calls.csv").open() as f:
        vals=list(csv.DictReader(f))
    micro={}
    for h in ("native","vector","analytic_FG"):
        observed=[r for r in vals if r["backend"]==h]
        micro[h]={"per_call_us":ds([float(v["mean_ns"])/1e3 for v in observed])}
        if h!="analytic_FG":
            micro[h]["tracemalloc_peak_bytes"]=ds([int(v["python_traced_peak_bytes"]) for v in observed])
    summary["microbench"]=micro
    dump(root/"supplemental_summary.json",summary)


if __name__=="__main__":
    main()

