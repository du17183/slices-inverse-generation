"""Create the P12 deliverables from recorded outputs; never run QE."""
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from assets import ROOT, write_json
from offline_inventory import table, read
from pilot import PANELS


def data(path):
    return json.loads(path.read_text())


def rounded(x, precision=4):
    return f"{x:.{precision}f}" if isinstance(x, (int, float)) else "未得"


def statuses():
    jobs = {}
    observed = defaultdict(dict)
    samples = ROOT / "audit/agm_cpu_live.jsonl"
    if samples.exists():
        for line in samples.read_text().splitlines():
            try:
                ranks = json.loads(line)["ranks"]
            except json.JSONDecodeError:
                continue  # observer can still be writing the last line
            for rank in ranks:
                key = (rank["pid"], rank["create_time"])
                seconds = rank["user_s"] + rank["system_s"]
                previous = observed[rank["task"]].get(key, 0.)
                observed[rank["task"]][key] = max(previous, seconds)
    for m in sorted((ROOT / "calculations").glob("*/*/metadata.json")):
        status_path = m.with_name("status.json")
        row = data(status_path) if status_path.exists() else {**data(m), "pass_execution": False, "incomplete": True}
        if row["id"] in jobs:
            raise ValueError("Duplicate task")
        log = m.with_name("stdout.log").read_text(errors="replace")
        bfgs = re.findall(r"bfgs converged in\s+\d+ scf cycles and\s+(\d+) bfgs steps", log, re.I)
        if not bfgs:
            bfgs = re.findall(r"number of bfgs steps\s*=\s*(\d+)", log, re.I)
        row["bfgs_steps_exact"] = int(bfgs[-1]) if bfgs else None
        row["qe_parallel_section_present"] = "Parallel routines" in log
        for name in ("PWSCF", "fft_scatter", "fft_scatt_xy", "fft_scatt_yz"):
            pattern = rf"^\s*{name}\s*:\s*\S+\s+CPU\s+([0-9.]+)s\s+WALL"
            val = re.findall(pattern, log, re.M)
            row[f"{name}_wall_s"] = float(val[-1]) if val else None
        scatter = (row["fft_scatt_xy_wall_s"], row["fft_scatt_yz_wall_s"])
        if row["fft_scatter_wall_s"] is None and all(v is not None for v in scatter):
            row["fft_scatter_wall_s"] = sum(scatter)
        if row.get("cpu_core_h") is not None:
            row["cpu_clock_source"] = "GNU_TIME_LAUNCHER_AND_WAITED_CHILDREN"
        elif observed.get(row["id"]):
            row["cpu_clock_source"] = "PROC_PER_RANK_LOWER_BOUND"
            row["sampled_cpu_core_h_lower_bound"] = sum(observed[row["id"]].values())/3600
        elif row.get("sampled_cpu_core_h_lower_bound") is not None:
            row["cpu_clock_source"] = "PROC_PER_RANK_LOWER_BOUND"
        else:
            row["cpu_clock_source"] = "MISSING"
        row["path"] = str(m.parent.relative_to(ROOT))
        jobs[row["id"]] = row
    return jobs


def write_text(where, document):
    (ROOT / where).write_text(document.strip() + "\n")


def resolve_state(formula):
    folder = ROOT / "structures" / formula
    alt = folder / "workflow_status_pool8.json"
    return alt if alt.exists() else folder / "workflow_status.json"


def choose_stage(jobs, state, formula, stage):
    prefix = f"{formula}_{stage}"
    choices = [i for i in state.get("tasks", []) if i in (prefix, prefix+"_pool8")]
    return jobs.get(choices[-1] if choices else prefix, {})


def summarize_parallel(jobs):
    p = ROOT / "audit/parallel_benchmark.json"
    bench = data(p) if p.exists() else None
    rankjobs = [jobs[k] for k in ("Si_bench1", "Si_bench2", "Si_bench4", "Si_bench8") if k in jobs]
    lines = [
        "# Si CPU 并行测试", "",
        "同一输入固定 7×7×7、30/240 Ry、MPI 单 k 池，OpenMP 每 rank 1。使用本机物理核，无任务并发。",
        "端到端加速以单核监督器墙钟为分母。QE FFT 散发是包括局部复制与通信的计时，未独立测量 MPI 网络延迟。", "",
        "| MPI rank | 墙钟 s | CPU s | CPU 核时 | 聚合峰值 RSS MiB | 加速 | 效率 | QE FFT 散发 s | 收敛 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    baseline = rankjobs[0].get("wall_s") if rankjobs else None
    for r in rankjobs:
        speed = baseline/r["wall_s"] if baseline and r.get("wall_s") else None
        lines.append("| " + " | ".join([
            str(r["mpi"]), rounded(r.get("wall_s"),2), rounded(r["cpu_core_h"]*3600,2) if r.get("cpu_core_h") is not None else "未得",
            rounded(r.get("cpu_core_h"),6), rounded(r.get("peak_aggregate_rss_MiB_sampled"),1),
            rounded(speed,3), rounded(speed/r["mpi"],3) if speed else "未得",
            rounded(r.get("fft_scatter_wall_s"),3), "通过" if r["pass_execution"] else "失败",
        ]) + " |")
    if bench:
        lines += ["", f"正式选择 **{bench['chosen']} rank**。不同并行度的能量 spread 为 "
                  f"`{bench['energy_spread_eV_atom']:.3g} eV/atom`。只对 Si 设置实测扩展效率。"]
    write_text("audit/CPU_Parallel_Audit.md", "\n".join(lines))


def compare_historical(pilots, rows):
    source = {r["formula"]: r for r in pilots}
    pairs = []
    for r in rows:
        s = source[r["formula"]]
        pred = float(s["terminal_bandgap_alignn_eV"]) if s.get("terminal_bandgap_alignn_eV") else None
        v = r["indirect_gap_eV"]
        fair = bool(r["physics_contract_pass"] and v is not None and pred is not None)
        pairs.append({
            "formula": r["formula"], "request_id": s["request_id"], "input_cif_sha256": s["CIF_ID"],
            "historical_MLIP_Eform_eV_atom": s.get("terminal_formation_energy_ml_eV_atom"),
            "DFT_Eform_eV_atom": None, "historical_ALIGNN_gap_eV_input_geometry": pred,
            "DFT_gap_eV_PBE_relaxed_mesh": v, "DFT_direct_gap_eV_relaxed_mesh": r["direct_gap_eV"],
            "DFT_electronic_class": r["classification"], "gap_pair_admitted": fair,
            "pred_minus_dft_eV": pred-v if fair else None,
            "abs_delta_eV": abs(pred-v) if fair else None,
            "ALIGNN_near_metal_proxy_lt_0p05": pred < .05 if pred is not None else None,
            "DFT_metal_for_admitted_pair": r["classification"] == "metal" if fair else None,
            "note": "Historical predictor on input geometry versus scalar PBE at its relaxed endpoint"
                    " (both geometry and evaluator can differ). Controls have no historical prediction.",
        })
    table(ROOT / "results/MLIP_DFT_Comparison.csv", pairs)
    d = np.array([r["pred_minus_dft_eV"] for r in pairs if r["gap_pair_admitted"]])
    return dict(n=len(d), mae=float(np.mean(abs(d))), rmse=float(np.sqrt(np.mean(d*d))),
                bias_pred_minus_DFT=float(np.mean(d))) if len(d) else dict(n=0)


def scenario(pilots, rows, jobs):
    frame = read(ROOT / "audit/P11_cost_frame.csv")
    panel = [r for r in frame if r["selected"] == "True"]
    anchors = []
    for p in pilots:
        completed = [r for r in jobs.values() if r["formula"] == p["formula"] and "bench" not in r["id"]
                     and r.get("pass_execution") and r.get("cpu_core_h") is not None]
        use = [r for r in completed if r["mode"] in ("scf", "vc-relax", "nscf")
               and "cutoff_lattice_probe" not in r["id"] and "mpi_pool8_anchor" not in r["id"]]
        if {r["mode"] for r in use} < {"scf", "vc-relax", "nscf"}:
            continue
        anchors.append({"formula": p["formula"], "core_hours": sum(r["cpu_core_h"] for r in use),
                        "standard_work_index": float(p["proxy_work"])})
    if not anchors:
        return {"status":"No end-to-end measured anchor", "anchors": []}
    rates = [a["core_hours"]/a["standard_work_index"] for a in anchors]
    # Measured range across small workflows, multiplied by 1/3 and 3 stress-test factors.
    results = []
    for name, subset in (("A_RANDOM_20", panel), ("Legacy_354", frame)):
        total = sum(float(r["proxy_work"]) for r in subset)
        elements = sorted({e for r in subset for e in r["elements"].split(";")})
        # Reference-state allowance uses light (1/2x min) and complex (2x max) measured pilot cost.
        ref_lo = len(elements) * min(a["core_hours"] for a in anchors) / 2
        ref_hi = len(elements) * max(a["core_hours"] for a in anchors) * 2
        results.append({"frame": name, "n":len(subset), "elements":len(elements),
            "min_sites":min(int(r["nat"]) for r in subset), "max_sites":max(int(r["nat"]) for r in subset),
            "candidate_lo": total*min(rates)/3, "candidate_hi": total*max(rates)*3,
            "elements_lo":ref_lo, "elements_hi":ref_hi,
            "competitors": "UNESTIMATED_NO_PHASE_SET"})
    return {"status":"Measured anchors, model extrapolation only", "anchors": anchors, "scenarios":results}


def main():
    jobs = statuses()
    pilots = read(ROOT / "audit/pilot_input_metadata.csv")
    stages = []
    conv = []
    costs = []
    for row in jobs.values():
        keys = ("id", "formula", "mode", "grid", "input_no_symmetry_nk", "nk_irreducible", "mpi", "omp",
                "cpu_ids", "k_pools", "wall_s", "gnu_wall_s", "user_s", "system_s", "cpu_core_h",
                "cpu_clock_source", "sampled_cpu_core_h_lower_bound",
                "peak_aggregate_rss_MiB_sampled", "gnu_single_peak_rss_MiB", "scf_iterations",
                "scf_tracks", "bfgs_steps_exact", "returncode", "timed_out", "path")
        costs.append({k:row.get(k) for k in keys})
        stages.append({k:row.get(k) for k in (
            "id", "formula", "mode", "spin", "grid", "nk_irreducible", "cutoff_wfc_Ry", "cutoff_rho_Ry",
            "scf_iterations", "scf_final_iterations", "electronic_fail_count", "total_energy_eV",
            "max_force_eV_A", "max_abs_stress_GPa", "bfgs_converged", "bfgs_steps_exact", "job_done",
            "classification", "indirect_gap_eV", "direct_gap_eV", "magnetization_total",
            "magnetization_absolute", "returncode", "timed_out", "pass_execution", "parse_error", "path",
        )})
    table(ROOT / "results/CPU_Cost.csv", costs)
    table(ROOT / "convergence/SCF_Convergence.csv", stages)
    rows = []
    for f in PANELS:
        source = next(r for r in pilots if r["formula"] == f)
        out = resolve_state(f)
        w = data(out) if out.exists() else {}
        for c in w.get("comparison", []):
            a, b = jobs[c["a"]], jobs[c["b"]]
            conv.append({"formula": f, **c, "grid_a": a["grid"], "grid_b": b["grid"],
                         "cutoff_a_Ry": a["cutoff_wfc_Ry"], "cutoff_b_Ry": b["cutoff_wfc_Ry"],
                         "rho_a_Ry": a["cutoff_rho_Ry"], "rho_b_Ry": b["cutoff_rho_Ry"]})
        init = choose_stage(jobs, w, f, f"init_{w.get('chosen_spin','none')}")
        relax = choose_stage(jobs, w, f, "cell_ions")
        final = choose_stage(jobs, w, f, "final")
        dense = jobs.get(w.get("primary_spectrum", ""), {})
        m = [j for j in jobs.values() if j["formula"] == f and "bench" not in j["id"]]
        rows.append({
            "formula": f, "sites": source["nsites"], "identity": source["CIF_ID"],
            "phase": w.get("stage", "not_launched"), "failure": w.get("error"), "initial_scf_pass": init.get("pass_execution", False),
            "spin":w.get("chosen_spin"), "cutoff_pass": w.get("cutoff_pass"), "kpoint_pass": w.get("kpoint_pass"),
            "relax_bfgs_converged": relax.get("bfgs_converged"), "relax_quality_pass": w.get("geometry_pass"),
            "relax_steps": relax.get("bfgs_steps_exact"),
            "final_scf_pass": w.get("final_scf_pass", False), "gap_mesh_pass": w.get("gap_pass", False),
            "physics_contract_pass": w.get("pass", False),
            "relax_energy_eV": relax.get("total_energy_eV"), "final_energy_eV": final.get("total_energy_eV"),
            "final_pressure_stress_max_GPa": final.get("max_abs_stress_GPa", relax.get("max_abs_stress_GPa")),
            "final_force_max_eV_A": final.get("max_force_eV_A", relax.get("max_force_eV_A")),
            "original_volume_A3": source["volume_A3"], "final_volume_A3": relax.get("volume_A3"),
            "final_a_b_c_A": relax.get("lattice_abc_A"),
            "final_min_periodic_distance_A": relax.get("min_periodic_distance_A"),
            "DFT_formation_energy_eV_atom": None,
            "data_status_Eform": "NO_CONSISTENT_ELEMENT_REFERENCES",
            "classification": dense.get("classification"), "indirect_gap_eV": dense.get("indirect_gap_eV"),
            "direct_gap_eV": dense.get("direct_gap_eV"), "final_spectrum_grid": dense.get("grid"),
            "job_count": len(m), "measured_CPU_core_h":sum(j.get("cpu_core_h",0) for j in m),
            "measured_job_wall_s":sum(j.get("wall_s",0) for j in m),
            "additional_sampled_core_h_lower_bound":sum(j.get("sampled_cpu_core_h_lower_bound",0) for j in m),
            "maximum_sampled_rss_MiB":max((j.get("peak_aggregate_rss_MiB_sampled",0) for j in m), default=0),
        })
    for name, filters in (("Cutoff_Convergence.csv", ("cutoff",)),
                          ("Kpoint_Convergence.csv", ("kpoint", "nscf_gap"))):
        selected = [c for c in conv if c["family"] in filters]
        if selected:
            table(ROOT / "convergence" / name, selected)
    table(ROOT / "results/DFT_Results.csv", rows)
    comparison = compare_historical(pilots, rows)
    summarize_parallel(jobs)
    budget = scenario(pilots, rows, jobs)
    write_json(ROOT / "results/budget_scenario.json", budget)
    write_json(ROOT / "results/analysis_summary.json", {
        "rows": rows, "job_count": len(jobs), "completed_jobs": sum(j["pass_execution"] for j in jobs.values()),
        "timed_jobs": sum(j.get("cpu_core_h") is not None for j in jobs.values()),
        "total_measured_core_h": sum(j.get("cpu_core_h", 0) for j in jobs.values()),
        "additional_sampled_core_h_lower_bound": sum(
            j.get("sampled_cpu_core_h_lower_bound",0) for j in jobs.values()),
        "total_job_wall_s": sum(j.get("wall_s", 0) for j in jobs.values()),
        "fully_timed_job_wall_s": sum(j.get("wall_s", 0) for j in jobs.values() if j.get("cpu_core_h") is not None),
        "comparison": comparison,
    })


if __name__ == "__main__":
    main()
