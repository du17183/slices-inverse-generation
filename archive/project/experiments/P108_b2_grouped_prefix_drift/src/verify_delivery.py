"""CPU-only integrity and reporting checks for the P108 delivery."""
import re
from collections import Counter
from common108 import *

EXPECTED=(
    "B2_production_integration","B2_correctness_validation","B2_performance_baseline",
    "B2_final_decision","vllm_compatibility","prefix_drift_diagnosis","grouped_prefix_drift_formulation",
    "prefix_group_data_audit","related_work","novelty_audit","algorithm_candidates","regularization_risk_analysis",
    "P109_preregistered_design","final_decision","next_stage_recommendation")
TABLES=("prefix_drift_results","group_dispersion","group_support_statistics","algorithm_candidate_comparison",
        "literature_catalog","B2_integration_results","compute_estimates")

def receipt(path,kind):
    data=path.read_text()
    def match(pat):
        return re.search(pat,data,re.M).group(1)
    wall=match(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([0-9:.]+)")
    seconds=0.
    for part in wall.split(":"):seconds=seconds*60+float(part)
    return dict(kind=kind,log=str(path.relative_to(HERE)),elapsed_s=seconds,
                user_s=float(match(r"User time \(seconds\): ([0-9.]+)")),
                system_s=float(match(r"System time \(seconds\): ([0-9.]+)")),
                max_rss_kib=int(match(r"Maximum resident set size \(kbytes\): (\d+)")),
                exit=int(match(r"Exit status: (\d+)")),gpu_h=0)

def main():
    import os
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    assert (L/"host.txt").read_text().strip()=="compute-2"
    logs=[("scheduler_cpu","scheduler regression"),("prefix_groups_cpu_attempt_001","initial grouping"),
          ("prefix_groups_cpu","final grouping"),("archive_audit_cpu_attempt_001","initial archive audit"),
          ("archive_audit_cpu","sealed archive audit"),("locked_entrypoint_cpu","actual FP32 load, no forward"),
          ("diagnostic_tests","mathematics"),("archived_strata_cpu","historical descriptive breakdown")]
    timings=[receipt(L/f"{name}.log",kind) for name,kind in logs]
    assert [t["exit"] for t in timings]==[0,0,0,1,0,0,0,0]
    save(M/"P108_CPU_resource_ledger.json",dict(host="compute-2",visible_cuda="",gpu_h=0,
        actual_frozen_checkpoint_forward=0,reconstruction=0,proxy_forward=0,training_updates=0,
        time_scope="GNU time for execution commands; excludes document editing and web literature reading",
        total_measured_wall_s=sum(t["elapsed_s"] for t in timings),
        total_measured_cpu_s=sum(t["user_s"]+t["system_s"] for t in timings),runs=timings))
    for n in EXPECTED:assert (R/f"P108_{n}.md").is_file(),n
    for n in TABLES:assert rows(R/f"P108_{n}.csv"),n
    for line in (M/"prereg.sha256").read_text().splitlines():
        checksum,p=line.split("  ",1)
        assert sha(HERE/p)==checksum
    history=rows(M/"P108_historical_manifest.csv")
    assert len({x["path"] for x in history})==len(history)
    for r in history:assert sha(PROJECT/r["path"])==r["sha256"],r["path"]
    support=rows(R/"P108_group_support_statistics.csv")
    members=rows(M/"P108_prefix_group_manifest.csv")
    groups=rows(R/"P108_group_dispersion.csv")
    strict=[r for r in groups if r["panel"]=="P104" and r["type"]=="same_structure_equivalent"]
    assert len(strict)==5201 and sum(int(x["n"]) for x in strict)==10427
    assert all(int(x["supports_count"])==1 and not x["group_mean_kl"] for x in strict)
    assert len(members)==sum(int(x["n"]) for x in groups)
    d=read(M/"group_build_summary.json")
    assert d["cross_split_views"]==0 and d["p38"]["vectors"]==62529
    assert d["d20000"]["anchors"]==59715
    assert all(not int(x["groups"]) for x in support if x["type"]=="same_partial_graph")
    assert Counter(x["type"] for x in rows(D/"archived_prefix_pair_metrics.csv"))=={
        "same_local_semantics":417,"same_property":570,"same_property_different_stage":570}
    scopes=read(M/"scheduler_cpu_gate.json")
    assert [g["n"] for g in scopes]==[22,7] and all(g["passed"] for g in scopes)
    assert "Ran 6 tests" in (L/"diagnostic_tests.log").read_text()
    strict_load="real checkpoint forward calls=0" in (L/"locked_entrypoint_cpu.log").read_text()
    assert strict_load
    errors=[]
    for path in (HERE/"README.md",*sorted(R.glob("*.md"))):
        for link in re.findall(r"\]\(([^ )]+)\)",path.read_text()):
            if "://" in link:continue
            target=link.split("#",1)[0]
            if target and not (path.parent/target).exists() and target!="SHA256SUMS":errors.append((str(path),target))
    assert not errors,errors
    papers=rows(R/"P108_literature_catalog.csv")
    assert len({p["primary_url"] for p in papers})==32 and all(p["authors"] and p["objective"] for p in papers)
    seal_summary=Counter("historical_expected_hash" if row["expected_sha256"] else "observed_snapshot_hash" for row in history)
    save(M/"P108_delivery_verification.json",dict(status="PASS",frozen_inputs=len(history),provenance_counts=seal_summary,
         required_reports=len(EXPECTED),primary_sources=len(papers),strict_groups=len(strict),
         strict_forced_singleton_groups=sum(int(r["support_max"])==1 for r in strict),
         strict_label_token_disagreement=sum(int(r["label_token_variants"])>1 for r in strict),
         strict_label_event_disagreement=sum(int(r["next_event_variants"])>1 for r in strict),
         historical_probability_pairs=d["pair_count"],eligible_aligned_logits_pairs=0,
         experiment_decision="BLOCKED",engineering_cpu="PASS",gpu_h=0))

if __name__=="__main__":main()
