"""Fixed-state comparisons and performance accounting from saved P13 evidence."""
import csv
import statistics
import time

import numpy as np

from structure_metrics import ROOT, as_atoms, compare, load, policy, state_sha, write_json


def csv_out(path, rows):
    p=ROOT/path
    with p.open("w") as f:
        keys=list(dict.fromkeys(k for r in rows for k in r))
        w=csv.DictWriter(f,fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def read_optional(p):
    return load(p) if p.is_file() else None


def force_difference(y,x):
    a,b=np.asarray(y),np.asarray(x)
    delta=a-b
    k=(np.linalg.norm(a,axis=-1)>1e-5)&(np.linalg.norm(b,axis=-1)>1e-5)
    cos = np.sum(a[k]*b[k],axis=-1) / (
        np.linalg.norm(a[k],axis=-1)*np.linalg.norm(b[k],axis=-1)) if k.any() else []
    return dict(force_component_mae_eV_A=float(np.abs(delta).mean()),
                force_component_rmse_eV_A=float(np.sqrt(np.mean(delta*delta))),
                max_vector_delta_eV_A=float(np.linalg.norm(delta,axis=1).max()),
                mean_force_direction_cosine=float(np.mean(cos)) if k.any() else None,
                directional_atoms=int(k.sum()),target_MaxF=float(np.linalg.norm(a,axis=-1).max()),
                reference_MaxF=float(np.linalg.norm(b,axis=-1).max()))


def stress_difference(y,x):
    a,b=np.asarray(y),np.asarray(x)
    delta=a-b
    return dict(stress_component_mae_GPa=float(np.abs(delta).mean()),
                max_component_delta_GPa=float(np.abs(delta).max()),
                target_max_abs_GPa=float(np.abs(a).max()),reference_max_abs_GPa=float(np.abs(b).max()),
                target_pressure_GPa=-float(np.trace(a))/3,reference_pressure_GPa=-float(np.trace(b))/3)


def scan_results():
    plan=policy()
    refs=load(ROOT/"audit/source_manifest.json")["inputs"]
    sp,rl,energy,force,stress,geometries,ts,ms,pbe_gaps=[],[],[],[],[],[],[],[],[]
    arms=("1m","5m","nequip_s","nequip_l")
    monitor=ROOT/"performance/formal_gpu_monitor.jsonl"
    if monitor.is_file():
        samples=[load_line for line in monitor.read_text().splitlines() if line and
                 "error" not in (load_line:=__import__("json").loads(line))]
    else:
        samples=[]
    def record(meta,r,warm):
        section=[q for q in samples if meta["backend"] in ("1m","5m") and r["start_epoch"]<=q["epoch"]<=r["end_epoch"]]
        gpu=[v["cuda_event_s"] for v in warm if v.get("cuda_event_s") is not None]
        total_cpu=r.get("process_cpu_s",sum(v["process_cpu_s"] for v in warm))
        ts.append({**meta,"wall_s":r["wall_s_total"],"cpu_process_s":total_cpu,
                   "cpu_process_util_one_core_pct":100*total_cpu/r["wall_s_total"],
                   "probe_count":len(warm),"efs_median_wall_s":statistics.median(v["wall_s"] for v in warm) if warm else None,
                   "device_event_sum_s":sum(gpu) if gpu else None,"device_event_median_s":statistics.median(gpu) if gpu else None,
                   "host_loop_wall_minus_efs_s":r["wall_s_total"]-sum(v["wall_s"] for v in warm),
                   "device_util_pct_sample_mean":statistics.mean(v["gpu_util_pct"] for v in section) if section else None,
                   "nvml_sample_n":len(section)})
        if "peak_allocated_MiB" in r:
            ms.append({**meta,**{k:r[k] for k in ("peak_allocated_MiB","peak_reserved_MiB")},
                       "board_peak_used_sample_MiB":max((v["used_MiB"] for v in section),default=None)})
    def paired(f,kind,label,reference,a,b):
        meta=dict(formula=f,geometry=kind,backend=label,reference=reference)
        if a["state_sha256"] != b["state_sha256"]:
            raise ValueError(f"E/F/S state hash mismatch: {meta}")
        force.append({**meta,**force_difference(a["forces_eV_A"],b["forces_eV_A"])})
        stress.append({**meta,**stress_difference(a["stress_GPa"],b["stress_GPa"])})
    for f,src in refs.items():
        root=ROOT/"structures"/f
        reference={k:read_optional(root/f"pbe_{k}_efs.json") for k in ("input","pbe_final")}
        pbe_gaps.append(dict(formula=f,pbe_status="PASS" if src["dft_final_exists"] else "NO_ADMITTED_DFT_ENDPOINT",
                             pbe_indirect_eV=src.get("pbe_indirect_gap_eV"),pbe_direct_eV=src.get("pbe_direct_gap_eV"),
                             historical_ALIGNN_input_eV=src.get("historical",{}).get("terminal_bandgap_alignn_eV"),
                             source=src.get("pbe_spectrum_source")))
        evaluated={}
        end={}
        for arm in arms:
            vals={}
            for kind in ("input","pbe_final"):
                p=ROOT/"single_point"/arm/f/kind/"result.json"
                r=read_optional(p)
                if r is None:
                    continue
                sp.append(dict(formula=f,geometry=kind,backend=arm,status=r["status"],source=str(p.relative_to(ROOT))))
                if r["status"]!="PASS":
                    continue
                timings=r["warm"] or [r["cold_calc"]]
                record(dict(formula=f,backend=arm,stage=f"single_{kind}"),r,timings)
                e=r["cold_calc"]
                vals[kind]=e
                if reference[kind] and reference[kind]["admitted"]:
                    paired(f,kind,arm,"PBE",e,reference[kind])
            evaluated[arm]=vals
            for mode in ("fixed","cell"):
                p=ROOT/"relaxation"/arm/f/mode/"result.json"
                r=read_optional(p)
                if r is None:
                    continue
                d=r.get("geometry") or {}
                final=r.get("final") or {}
                rl.append(dict(formula=f,backend=arm,mode=mode,status=r["status"],steps=r["steps"],error=r.get("error"),
                               MaxF_eV_A=final.get("max_force_eV_A"),stress_max_GPa=final.get("max_abs_stress_GPa"),
                               volume_A3=d.get("volume_A3"),min_distance_A=d.get("min_periodic_distance_A"),
                               spacegroup=d.get("spacegroup_number"),
                               energy_initial_eV=(r.get("initial") or {}).get("energy_eV"),
                               energy_final_eV=final.get("energy_eV"),source=str(p.relative_to(ROOT))))
                import json
                steps=[json.loads(x) for x in (p.parent/"steps.jsonl").read_text().splitlines()]
                record(dict(formula=f,backend=arm,stage=f"relax_{mode}",steps=r["steps"]),r,steps)
                if not r["status"].startswith("CONVERGED"):
                    continue
                path=p.parent/"after.json"
                end[arm,mode]=path
                for target in ("input","pbe_final"):
                    path_ref=root/("normalized.json" if target=="input" else "pbe_final.json")
                    if not path_ref.is_file():
                        continue
                    begin=time.perf_counter()
                    row=compare(path,path_ref,plan)
                    geometries.append(dict(formula=f,backend=arm,mode=mode,reference=target,
                                           analysis_wall_s=time.perf_counter()-begin,**row))
        for a in arms:
            for b in arms:
                if a>=b:
                    continue
                for kind in ("input","pbe_final"):
                    va,vb=evaluated[a].get(kind),evaluated[b].get(kind)
                    if va and vb:
                        paired(f,kind,a,b,va,vb)
        for a,b in (("1m","5m"),("1m","nequip_s"),("5m","nequip_s")):
            for mode in ("fixed","cell"):
                if (a,mode) in end and (b,mode) in end:
                    begin=time.perf_counter()
                    row=compare(end[a,mode],end[b,mode],plan)
                    geometries.append(dict(formula=f,backend=a,mode=mode,reference=b,
                                           analysis_wall_s=time.perf_counter()-begin,**row))
        x,y=reference["input"],reference["pbe_final"]
        if x and y and x["admitted"] and y["admitted"]:
            same_settings=x["grid"]==y["grid"] and x["cutoff_wfc_Ry"]==y["cutoff_wfc_Ry"]
            delta=y["energy_per_atom_eV"]-x["energy_per_atom_eV"] if same_settings else None
            energy.append(dict(formula=f,backend="PBE",initial_E_eV_atom=x["energy_per_atom_eV"],
                               pbe_final_E_eV_atom=y["energy_per_atom_eV"],delta_common_geometries_eV_atom=delta,
                               same_numeric_settings=same_settings))
        for a,v in evaluated.items():
            if "input" in v and "pbe_final" in v:
                e0,ef=(v[k]["energy_per_atom_eV"] for k in ("input","pbe_final"))
                energy.append(dict(formula=f,backend=a,initial_E_eV_atom=e0,pbe_final_E_eV_atom=ef,
                                   delta_common_geometries_eV_atom=ef-e0,same_numeric_settings=True))
    csv_out("bandgap/pbe_reference.csv",pbe_gaps)
    for p,rows in (("single_point/summary.csv",sp),("relaxation/summary.csv",rl),
                   ("dft_comparison/energy_comparison.csv",energy),("dft_comparison/force_comparison.csv",force),
                   ("dft_comparison/stress_comparison.csv",stress),("dft_comparison/geometry_comparison.csv",geometries),
                   ("performance/gpu_timing.csv",[x for x in ts if x["backend"] in ("1m","5m")]),
                   ("performance/cpu_timing.csv",[x for x in ts if x["backend"].startswith("nequip")]),
                   ("performance/memory_profile.csv",ms)):
        csv_out(p,rows)
    write_json(ROOT/"audit/analysis_summary.json",dict(single=sp,relax=rl,energy=energy,force=force,stress=stress,
                                                      geometry=geometries,timing=ts,memory=ms))

if __name__=="__main__":
    scan_results()
