import csv
import re
from common107 import *

REPORTS=("row_waste_reaudit","scheduler_algorithm_design","scheduler_correctness","protocol","generation_results",
         "throughput_analysis","latency_analysis","c2_semantic_equivalence","compute_efficiency",
         "algorithmic_novelty_assessment","final_decision","next_stage_recommendation")
TABLES=("historical_batch_timeline","scheduler_comparison","per_request_latency","per_iteration_metrics",
        "gpu_resource_ledger","output_equivalence","structural_output_summary")
def rows(path):
    with path.open(newline="") as f:return list(csv.DictReader(f))

def main():
    for r in REPORTS:
        assert (REPORT/f"P107_{r}.md").stat().st_size>140,r
    for r in TABLES:
        assert len(rows(REPORT/f"P107_{r}.csv"))>0,r
    for r in ("checkpoint","request","scheduler"):
        assert (MANIFEST/f"P107_{r}_manifest.csv").is_file(),r
    for r in rows(MANIFEST/"P107_scheduler_manifest.csv"):
        assert sha(r["path"])==r["sha256"],r
    for ledger in (MANIFEST/"execution.sha256",MANIFEST/"prereg.sha256"):
        for line in ledger.read_text().splitlines():
            h,relative=line.split("  ",1)
            assert h==sha(HERE/relative),relative
    for row in rows(MANIFEST/"historical_input_hashes.csv"):
        assert sha(PROJECT/row["path"])==row["sha256"],row
    req=read(MANIFEST/"requests.json")
    assert len({x["request_id"] for x in req})==len({x["rng"] for x in req})==300
    assert len([x for x in req if x["split"]=="formal"])==240
    gpu=read(MANIFEST/"gpu_ledger.json")
    assert len({r["uuid"] for r in gpu})==1
    assert sum(r["gpu_held_s"] for r in gpu)<=5400 and all(r["released"] for r in gpu)
    d=read(MANIFEST/"decision_result.json")
    if read(MANIFEST/"formal_result.json")["status"]=="PASS":
        rows_match=rows(REPORT/"P107_output_equivalence.csv")
        assert len(rows_match)==3900 and all(r["equivalent"]=="True" for r in rows_match)
        if (HERE/"cif/structural_results.json").is_file():
            cif=read(HERE/"cif/structural_results.json")
            assert len(cif)==240 and len({x["request_id"] for x in cif})==240
            for row in cif:
                if row["status"]=="UNIQUE_CIF":
                    assert sha(row["cif"])==row["cif_sha256"]
    missing=[]
    for path in [HERE/"README.md",*(REPORT.glob("*.md"))]:
        for link in re.findall(r"\]\(([^)]+)\)",path.read_text()):
            if link.startswith(("http:","https:","#")):continue
            target=path.parent/link.split("#")[0]
            if target.name=="SHA256SUMS" and target.resolve()==HERE/"SHA256SUMS":continue
            if not target.exists():missing.append((str(path),link))
    assert not missing,missing
    logs=[]
    for name in ("audit_history_cpu","audit_history_cpu_retry","audit_history_cpu_final","cpu_mock_attempt1",
                 "freeze_cpu","state_signal_cpu","p96_evaluation_cpu","kernel_oom_audit_cpu"):
        p=LOG/f"{name}.log"
        if not p.is_file():continue
        text=p.read_text()
        def get(pattern):
            m=re.search(pattern,text,re.M)
            return m.group(1) if m else None
        logs.append(dict(stage=name,wall=get(r"Elapsed \(wall clock\) time .*: ([0-9:.]+)$"),
             sys_s=get(r"System time \(seconds\): (\S+)"),user_s=get(r"User time \(seconds\): (\S+)"),
             max_rss_kb=get(r"Maximum resident set size \(kbytes\): (\S+)"),exit=get(r"Exit status: (\S+)"),gpu_h=0))
    emit(LOG/"P107_cpu_resource_ledger.csv",logs)
    save(MANIFEST/"delivery_verification.json",dict(complete=True,requests=len(req),gpu_cost_s=sum(x["gpu_held_s"] for x in gpu),
         held_gpu_ids=[gpu[0]["uuid"]],formal_equivalence=d["formal_equivalence"],
         source_hashes_verified=len(rows(MANIFEST/"P107_scheduler_manifest.csv")),
         historical_input_hashes_verified=len(rows(MANIFEST/"historical_input_hashes.csv")),
         retained_decision=d["algorithm"],links=True))
    files=sorted(p for p in HERE.rglob("*") if p.is_file() and not p.is_symlink() and p.name!="SHA256SUMS"
                 and not p.is_relative_to(LOG/"cache") and not p.is_relative_to(LOG/"tmp"))
    (HERE/"SHA256SUMS").write_text("".join(f"{sha(p)}  {p.relative_to(HERE)}\n" for p in files))

if __name__=="__main__":
    main()

