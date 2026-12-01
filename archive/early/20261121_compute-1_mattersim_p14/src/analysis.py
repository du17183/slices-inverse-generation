"""Pair frozen structures by identity and summarize quality, timing and rollout scenarios."""
import collections
import itertools
import json
import math
from pathlib import Path

import numpy as np
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.analysis.structure_matcher import StructureMatcher
from scipy.stats import fisher_exact, binomtest

from dataset import csv_out, read
from paired_evaluation import DIRS, movement
from screen import measure
from structure_metrics import ROOT, as_atoms, load, policy, write_json

ARMS=tuple(DIRS)


def opt_read(path):
    return load(path) if path.is_file() else {"status":"NOT_RUN"}


def conv(r):
    return r["status"].startswith("CONVERGED")


def quant(x):
    vals=list(x)
    if not vals:
        return {}
    return dict(zip(("p50_s","p90_s","p95_s","max_s"),map(float,np.quantile(vals,[.5,.9,.95,1]))))


def compact_site_delta(g,h):
    v,w=np.asarray(g),np.asarray(h)
    n=max(v.shape[1],w.shape[1])
    return float(np.any(np.pad(v,((0,0),(0,n-v.shape[1])))!=np.pad(w,((0,0),(0,n-w.shape[1]))),axis=1).mean())


def main():
    plan=policy()
    matcher=StructureMatcher(**plan["matcher"])
    cohort=load(ROOT/"sampling/manifest.json")
    frame=read(ROOT/"sampling/population_strata.csv")
    env={}
    samples={}
    for arm in ("1m","5m"):
        path=ROOT/"performance"/f"{arm}_gpu_monitor.jsonl"
        if path.is_file():
            samples[arm]=[x for l in path.read_text().splitlines() if "util_pct" in (x:=json.loads(l)) or "gpu_util_pct" in x]
    rng=np.random.default_rng(20261121)
    qrows=[]; zrows=[]; geo=[]; dis=[]; trows=[]; mrows=[]; matched=[]; rates=[]
    totals={}
    for r in cohort:
        k=r["structure_id"]
        states={}
        for arm,folder in DIRS.items():
            p=ROOT/"single_point"/folder/k/"result.json"
            q=opt_read(p)
            if q["status"]=="PASS" and (q["input_sha256"]!=r["cif_sha256"] or q["state_sha256"]!=r["state_sha256"]):
                raise ValueError("Paired E/F/S input identity mismatch")
            states[arm]=dict(point=q)
            by_stage={}
            for stage in ("single","fixed","cell"):
                p=ROOT/"relaxation"/folder/k/stage/"result.json" if stage!="single" else p
                v=opt_read(p)
                if stage!="single":
                    states[arm][stage]=(p.parent,v)
                if v["status"]!="NOT_RUN" and v["input_sha256"]!=r["cif_sha256"]:
                    raise ValueError("Trajectory input identity mismatch")
                if v["status"] in ("SKIPPED","NOT_RUN"):
                    wall=v.get("wall_total_s",None)
                else:
                    wall=v["wall_total_s"]
                by_stage[stage]=wall
                obs=[d for d in samples.get(arm,[]) if v.get("start_epoch",1e20)<=d["epoch"]<=v.get("end_epoch",-1)]
                t=dict(structure_id=k,backend=arm,stage=stage,stratum=r["stratum"],nat=r["nat"],status=v["status"],
                           wall_s=wall,process_cpu_s=v.get("process_cpu_s"),wall_prep_s=v.get("cpu_prep_wall_s"),
                           efs_wall_s=v.get("efs_wall_s",v.get("wall_s")),
                           gpu_timeline_s=v.get("efs_cuda_s",v.get("cuda_event_s")),
                           efs_count=v.get("efs_count",int(v["status"]=="PASS")),
                           measured_step_count=v.get("steps"),
                           gpu_util_pct_sample_mean=float(np.mean([d["gpu_util_pct"] for d in obs])) if obs else None,
                           gpu_util_sample_count=len(obs))
                trows.append(t)
                if arm in ("1m","5m"):
                    mrows.append(dict(structure_id=k,backend=arm,stage=stage,status=v["status"],
                                  peak_allocated_MiB=v.get("peak_allocated_MiB"),peak_reserved_MiB=v.get("peak_reserved_MiB"),
                                  board_peak_observed_MiB=max((d["used_MiB"] for d in obs),default=None)))
                f=(v.get("final") or {}) if stage!="single" else v
                g=r if stage=="single" else v.get("geometry") or {}
                volume_change=(g["volume_A3"]/r["volume_A3"]-1.) if "volume_A3" in g else None
                lattice_residual=None
                if volume_change is not None and "cell_condition" in g:
                    b=plan["guard"]
                    volume_bound=b["volume_ratio_max"]-1 if volume_change>=0 else 1-b["volume_ratio_min"]
                    lattice_residual=max(abs(volume_change)/volume_bound,g["cell_condition"]/b["max_cell_condition"])
                qrows.append(dict(structure_id=k,backend=arm,stage=stage,stratum=r["stratum"],nat=r["nat"],formula=r["formula"],
                      elements=r["elements"],status=v["status"],reason=v.get("reason",v.get("error")),steps=v.get("steps"),
                      codes="".join(v.get("codes",[])),hard_codes="".join(v.get("hard_codes",[])),
                      initial_eV_atom=(v.get("initial") or {}).get("energy_per_atom_eV"),
                      final_eV_atom=f.get("energy_per_atom_eV"),MaxF_eV_A=f.get("max_force_eV_A"),stress_max_GPa=f.get("max_abs_stress_GPa"),
                      volume_A3=g.get("volume_A3"),relative_volume_change_pct=None if volume_change is None else 100*volume_change,
                      cell_condition=g.get("cell_condition"),lattice_guard_residual=lattice_residual,
                      lattice_a_b_c_A=g.get("lattice_a_b_c_A"),angles_deg=g.get("angles_deg"),
                      min_periodic_distance_A=g.get("min_periodic_distance_A"),pair_distances=g.get("pair_min_A"),
                      mean_coordination=g.get("mean_coordination"),**(v.get("displacement") or {})))
                if stage!="single":
                    zrows.append(dict(structure_id=k,backend=arm,mode=stage,status=v["status"],codes="".join(v.get("codes",[])),
                                      hard_codes="".join(v.get("hard_codes",[])),reason=v.get("reason"),
                                      evidence_path=str(p.relative_to(ROOT))))
            defined=all(v is not None for v in by_stage.values())
            totals[k,arm]=sum(by_stage.values()) if defined else None
        for x,y in itertools.combinations(ARMS,2):
            sx,sy=states[x],states[y]
            r_pair=dict(structure_id=k,formula=r["formula"],system=r["elements"],stratum=r["stratum"],
                        relation=f"{x}–{y}",score_screen=r["sampling_score"],nat=r["nat"])
            if sx["point"]["status"]==sy["point"]["status"]=="PASS":
                r_pair.update(measure(sx["point"],sy["point"]))
            for stage in ("fixed","cell"):
                px,xv=sx[stage];py,yv=sy[stage]
                row={**r_pair,"mode":stage,"status_x":xv["status"],"status_y":yv["status"]}
                if conv(xv) and conv(yv):
                    ax,ay=as_atoms(px/"after.json"),as_atoms(py/"after.json")
                    if not np.array_equal(ax.numbers,ay.numbers):
                        raise ValueError("Endpoint species order mismatch")
                    m=movement(ax,ay)
                    g,h=xv["geometry"],yv["geometry"]
                    dv=100.*(g["volume_A3"]/h["volume_A3"]-1.)
                    cf=compact_site_delta(g["coordination"],h["coordination"])
                    fit=bool(matcher.fit(AseAtomsAdaptor.get_structure(ax),AseAtomsAdaptor.get_structure(ay),symmetric=True))
                    row.update(**m,volume_delta_pct=dv,coordination_changed_atom_fraction=cf,structurematcher_fit=fit,
                               min_distance_delta_A=g["min_periodic_distance_A"]-h["min_periodic_distance_A"],
                               risk=(not fit or abs(dv)>5 or m["rmsd_A"]>.25 or cf>.5))
                matched.append(row)
                if stage=="cell":
                    dis.append(row)
        one=states["1m"]; fixed=one["fixed"][1]; cell=one["cell"][1]
        rupdate=dict(structure_id=k,stratum=r["stratum"],nat=r["nat"],rare=(r["stratum"]=="rare" or r["f_block"]=="True"),
                 weight=r["request_multiplicity"],hard=bool(fixed.get("hard_codes") or cell.get("hard_codes")),
                 cell_fail=not conv(cell),flag_fghi=bool((set(fixed.get("codes",[]))|set(cell.get("codes",[])))&set("FGHI")),
                 upgrade=(r["stratum"]=="high_disagreement" or not conv(cell) or
                          bool((set(fixed.get("codes",[]))|set(cell.get("codes",[])))&set("HI"))))
        rates.append(rupdate)
    cat=lambda n: sum(1 for r in rates if r["stratum"]==n)
    tests=[]
    for metric in ("hard","cell_fail","flag_fghi"):
        hi=sum(r[metric] and r["stratum"]=="high_disagreement" for r in rates)
        lo=sum(r[metric] and r["stratum"]=="low_disagreement" for r in rates)
        nh,nl=cat("high_disagreement"),cat("low_disagreement")
        p=float(fisher_exact([[hi,nh-hi],[lo,nl-lo]]).pvalue) if nh and nl else None
        tests.append(dict(metric=metric,high_n=nh,high_events=hi,low_n=nl,low_events=lo,fisher_p=p))
    structs_groups={}
    for name,predicate in (
        ("all",lambda k:True),("n2_8",lambda k:k["nat"]<=8),("n9_16",lambda k:8<k["nat"]<=16),
        ("n17_20",lambda k:k["nat"]>16),("rare_sampled",lambda k:k["stratum"]=="rare"),
        ("f_block",lambda k:k["f_block"]=="True"),
        *((s,lambda k,s=s:k["stratum"]==s) for s in sorted({r["stratum"] for r in cohort}))
    ):
        structs_groups[name]={r["structure_id"] for r in cohort if predicate(r)}
    quantiles=[]
    for arm in ARMS:
        for name,ids in structs_groups.items():
            if not ids:
                continue
            for stage in ("single","fixed","cell","full_policy_total"):
                if stage=="full_policy_total":
                    vals=[totals[k,arm] for k in sorted(ids) if totals[k,arm] is not None]
                    quantiles.append(dict(backend=arm,group=name,stage=stage,n=len(ids),n_measured=len(vals),**quant(vals)))
                    continue
                rows=[r for r in trows if r["backend"]==arm and r["stage"]==stage and r["structure_id"] in ids]
                ok=[r for r in rows if r["wall_s"] is not None]
                subset=[r for r in qrows if r["backend"]==arm and r["stage"]==stage and r["structure_id"] in ids]
                # Timed, zero-cost delegated skip is kept in the full-policy times, not individual latency.
                vals=[r["wall_s"] for r in ok if r["status"]!="SKIPPED"]
                quantiles.append(dict(backend=arm,group=name,stage=stage,n=len(ids),n_measured=len(vals),
                    n_converged_or_point_ok=sum(r["status"].startswith("CONVERGED") or r["status"]=="PASS" for r in rows),
                    hard_events=sum(bool(r["hard_codes"]) for r in subset),
                    n_step_cap=sum(r["status"]=="STEP_CAP" for r in rows),n_skipped=sum(r["status"]=="SKIPPED" for r in rows),
                    mean_steps=float(np.mean([r["measured_step_count"] for r in ok if r["measured_step_count"] is not None])) if stage!="single" and ok else None,
                    cpu_core_h=sum(r["process_cpu_s"] or 0 for r in rows)/3600,
                    cuda_event_h=sum(r["gpu_timeline_s"] or 0 for r in rows)/3600,**quant(vals)))
    csv_out("geometry/geometry_metrics.csv",qrows)
    csv_out("geometry/anomaly_records.csv",zrows)
    csv_out("geometry/structure_matching.csv",matched)
    csv_out("disagreement/model_disagreement.csv",dis)
    csv_out("disagreement/high_low_tests.csv",tests)
    csv_out("performance/runtime_quantiles.csv",quantiles)
    csv_out("performance/gpu_timing.csv",[r for r in trows if r["backend"] in ("1m","5m")])
    csv_out("performance/cpu_timing.csv",trows)
    csv_out("performance/memory_profile.csv",mrows)
    csv_out("disagreement/routing_labels.csv",rates)
    by_stratum={s:[r for r in cohort if r["stratum"]==s] for s in sorted({r["stratum"] for r in cohort})}
    mult={s:sum(int(r["request_multiplicity"]) for r in frame if r["stratum"]==s) for s in by_stratum}
    lookup={r["structure_id"]:r for r in rates}

    # Estimate complete actual policy, including resource spent on failures.
    # Cluster multiplier calibrates known request counts in each stratum; bootstrap resamples structure IDs.
    expected={"1m_gpu": np.zeros(4000),"5m_gpu":np.zeros(4000),
              "1m_plus_5m_gpu":np.zeros(4000),"1m_plus_nequip_cpu_core":np.zeros(4000),"upgrade_requests":np.zeros(4000)}
    weighted_cell_success=np.zeros(4000)
    complete=all(v is not None for v in totals.values())
    grouped_cost=[]
    segment_predicates={
        "nat_2_8":lambda r:r["nat"]<=8,
        "nat_9_16":lambda r:8<r["nat"]<=16,
        "nat_17_20":lambda r:r["nat"]>16,
        "rare_priority_or_f_block":lambda r:r["rare"],
    }
    segment_cost={group:{name:np.zeros(4000) for name in ("requests","1m_gpu","5m_gpu","oams_cpu_core")}
                  for group in segment_predicates}
    if complete:
        for s,rows in by_stratum.items():
            ids=[r["structure_id"] for r in rows]
            n=len(ids)
            weights=np.array([r["request_multiplicity"] for r in rows],float)
            picks=rng.integers(0,n,(4000,n))
            m1,m5=[np.array([totals[k,arm] for k in ids]) for arm in ("1m","5m")]
            cpu=np.array([sum(t["process_cpu_s"] or 0 for t in trows if t["structure_id"]==k and t["backend"]=="nequip_s") for k in ids])
            up=np.array([lookup[k]["upgrade"] for k in ids])
            survive=np.array([not lookup[k]["cell_fail"] for k in ids])
            def scaled(x):
                return np.sum(weights[picks]*x[picks],axis=1)/weights[picks].sum(axis=1)*mult[s]
            expected["1m_gpu"]+=scaled(m1)
            expected["5m_gpu"]+=scaled(m5)
            expected["1m_plus_5m_gpu"]+=scaled(m1+m5*up)
            expected["1m_plus_nequip_cpu_core"]+=scaled(cpu*up)
            expected["upgrade_requests"]+=scaled(up)
            weighted_cell_success+=scaled(survive)
            for group,pred in segment_predicates.items():
                keep=np.array([pred(lookup[k]) for k in ids])
                segment_cost[group]["requests"]+=scaled(keep)
                segment_cost[group]["1m_gpu"]+=scaled(m1*keep)
                segment_cost[group]["5m_gpu"]+=scaled(m5*keep)
                segment_cost[group]["oams_cpu_core"]+=scaled(cpu*keep)
            grouped_cost.append(dict(stratum=s,n=n,raw_request_weight=mult[s],
                mean_1m_per_endpoint_s=float(np.average(m1,weights=weights)),
                mean_5m_per_endpoint_s=float(np.average(m5,weights=weights)),
                mean_cpu_nequip_core_s=float(np.average(cpu,weights=weights))))
        csv_out("performance/cost_strata.csv",grouped_cost)
    def interval(x):
        return list(map(float,np.quantile(x,[.025,.5,.975])))
    cost={k:interval(v if k=="upgrade_requests" else v/3600) for k,v in expected.items()} if complete else {}
    cost["resampling_repetitions"]=4000
    cost["accounted_requests"]=sum(mult.values())
    cost["raw_request_scenario_factor"]=3832/sum(mult.values())
    if complete:
        cost["raw_request_total"]={k:[y*3832/sum(mult.values()) for y in v] for k,v in cost.items() if isinstance(v,list)}
        cost["weighted_1m_joint_success"]=interval(weighted_cell_success/sum(mult.values()))
        cost["separate_size_and_rare_costs"]={
            s:{key:interval(v if key=="requests" else v/3600) for key,v in dic.items()} for s,dic in segment_cost.items()
        }
    qual={}
    for arm in ARMS:
        for stage in ("fixed","cell"):
            q=[z for z in qrows if z["backend"]==arm and z["stage"]==stage]
            n=len(q); k=sum(z["status"].startswith("CONVERGED") for z in q)
            z=1.959963984540054
            p_hat=k/n
            d=1+z*z/n
            center=(p_hat+z*z/(2*n))/d
            span=z*np.sqrt(p_hat*(1-p_hat)/n+z*z/(4*n*n))/d
            qual[f"{arm}_{stage}"]={"passed":k,"n":n,"wilson_95":[float(center-span),float(center+span)],
                      "status_counts":dict(collections.Counter(z["status"] for z in q)),
                      "codes":dict(collections.Counter(c for z in q for c in z["codes"]))}
    def outcome(arm,k):
        return next(x for x in qrows if x["backend"]==arm and x["structure_id"]==k and x["stage"]=="cell")
    gain=[]
    lost=[]
    for r in cohort:
        k=r["structure_id"]
        a,b=(outcome(arm,k) for arm in ("1m","5m"))
        record=dict(structure_id=k,formula=r["formula"],stratum=r["stratum"],nat=r["nat"],
                    status_1m=a["status"],status_5m=b["status"])
        if conv(a)!=conv(b):
            (gain if conv(b) else lost).append(record)
    csv_out("disagreement/5m_convergence_flips.csv",gain+lost)
    n_flips=len(gain)+len(lost)
    pairs_5m={"1m_fail_5m_pass":len(gain),"1m_pass_5m_fail":len(lost),"newly_converged":gain,"lost_convergence":lost,
              "exact_mcnemar_p":binomtest(len(gain),n_flips).pvalue if n_flips else 1.}
    rng_cmp=np.random.default_rng(20261122)
    for stage in ("fixed","cell"):
        first={r["structure_id"]:r for r in qrows if r["backend"]=="1m" and r["stage"]==stage and conv(r)}
        second={r["structure_id"]:r for r in qrows if r["backend"]=="5m" and r["stage"]==stage and conv(r)}
        common=sorted(set(first)&set(second))
        if not common:
            continue
        sub = pairs_5m[stage] = {"mutual_convergence_n":len(common)}
        for key in ("steps","MaxF_eV_A","stress_max_GPa","min_periodic_distance_A"):
            dif=np.array([second[k][key]-first[k][key] for k in common])
            sample=rng_cmp.choice(dif,(4000,len(dif)),replace=True)
            sub[key]=dict(mean=float(dif.mean()),median=float(np.median(dif)),mean_bootstrap_95=np.quantile(sample.mean(axis=1),[.025,.975]).tolist())
    pbe=[]
    for arm in ARMS:
        for f in ("Si","NaCl","BaS"):
            file=ROOT/"audit/PBE_controls"/arm/f"{f}.json"
            if file.is_file():
                r=load(file)
                pbe.append(dict(backend=arm,formula=f,state_sha256=r["state_sha256"],**measure(r,r["pbe"]),
                    max_abs_stress_delta_GPa=float(np.max(np.abs(np.asarray(r["stress_GPa"])-r["pbe"]["stress_GPa"])))))
    csv_out("geometry/pbe_control_errors.csv",pbe)
    report=dict(cohort=cohort,quantiles=quantiles,high_low=tests,cost=cost,completed=complete,
                pbe=pbe, rates=rates, risk_pairs=dis,status_rows=qrows,quality=qual,pairs_5m=pairs_5m)
    write_json(ROOT/"audit/analysis_summary.json",report)


if __name__=="__main__":
    main()
