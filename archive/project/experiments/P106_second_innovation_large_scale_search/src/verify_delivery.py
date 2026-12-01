from collections import Counter
from pathlib import Path
import re
import subprocess
from common106 import *

CSV_NAMES=("historical_experiment_matrix","generation_funnel_analysis","literature_catalog","algorithm_candidate_catalog",
           "candidate_ranking","compute_estimates","novelty_comparison")
REPORT_NAMES=("historical_experiment_matrix","stopped_research_registry","mattergpt_bottleneck_analysis","generation_funnel_analysis",
              "literature_review","algorithm_candidate_catalog","novelty_deduplication","candidate_feasibility","candidate_ranking",
              "top3_experiment_designs","compute_budget","final_decision","next_stage_recommendation")

def cpu_ledger():
    records=[]
    for p in sorted((OUT/"logs").glob("*_cpu.log")):
        content=p.read_text()
        def get(pattern):
            m=re.search(pattern,content,re.M)
            return m.group(1) if m else "UNKNOWN"
        records.append(dict(log=p.name,host="compute-2",wall=get(r"Elapsed \(wall clock\) time .*: ([0-9:.]+)$"),
            user_cpu_s=get(r"User time \(seconds\): (\S+)"),system_cpu_s=get(r"System time \(seconds\): (\S+)"),
            max_rss_kb=get(r"Maximum resident set size \(kbytes\): (\S+)"),exit_code=get(r"Exit status: (\S+)"),
            gpu_h=0,work="冻结文件读、纯 CPU 统计或审计，首轮解析/分隔符/语法失败保留"))
    emit(OUT/"logs/cpu_resource_ledger.csv",records)

def source_identity():
    p=stage(104)
    files=[ROOT/"configs/v4_source.sha256",ROOT/"reports/source_versions.csv",ROOT/"reports/code_audit.md",
           p/"manifests/P104_formal_sources.sha256",p/"manifests/P104_offline_sources.sha256",
           p/"manifests/P104_generation_manifest.csv",p/"manifests/training_contract.json",
           stage(103)/"src/equivalence_validator.py",stage(97)/"src/match97.py",stage(65)/"src/resample65.py",
           EXP/"P30_constrained_curriculum/src/sample30.py"]
    data=[]
    for f in files:
        assert f.is_file(),f
        data.append(dict(path=str(f.relative_to(ROOT)),sha256=sha(f),bytes=f.stat().st_size))
    worktree=ROOT/"repositories/SLICES-v4.0.2"
    head=subprocess.run(["git","-C",str(worktree),"rev-parse","HEAD"],text=True,capture_output=True,check=True).stdout.strip()
    dump(M/"source_identity.json",dict(official_source_git_head=head,project_root_git="not a standalone checkout",
         model_run_identity="P104 generation and training manifests; no checkpoint loaded",
         frozen_sources=data,python=__import__("sys").version,hostname=__import__("socket").gethostname()))

def verify():
    for name in CSV_NAMES:
        assert len(rows(R/f"P106_{name}.csv"))>0,name
    for name in REPORT_NAMES:
        assert (R/f"P106_{name}.md").stat().st_size>500,name
    for name in ("historical_experiment","literature","algorithm_candidate"):
        assert len(rows(M/f"P106_{name}_manifest.csv"))>0,name
    hist=rows(R/"P106_historical_experiment_matrix.csv")
    all_ids={int(re.match(r"P(\d+)",r["stage"])[1]) for r in hist}
    assert all_ids==set(range(14,106))
    assert {r["stage"] for r in hist if r["decision"]=="NOT LOCATED"}=={"P23","P84"}
    audit=rows(M/"funnel_input_files.csv")
    assert len(audit)==96
    assert sum(r["check"]=="MATCH" for r in audit)>=90
    tape=rows(D/"p104_request_funnel.csv")
    assert len(tape)==len({r["sample_id"] for r in tape})==1800
    assert sum(r["status"]=="UNIQUE_CIF" for r in tape)==1558
    assert sum(r["status"]=="PARAMETERIZED_FAMILY" for r in tape)==160
    incoming={r["stage"]:int(r["pass_count"]) for r in rows(R/"P106_generation_funnel_analysis.csv") if r["scope"]=="ALL_DESCRIPTIVE"}
    assert [incoming[k] for k in ("normal_EOS","native_graph","P96_finite_single_geometry_pass","E3_unique_per_arm_per_seed",
               "common_reference_novelty","ALIGNN_joint_yield","P0_joint_yield","BOTH_joint_yield")]==[1777,1738,1558,1557,1508,781,378,344]
    lib=rows(R/"P106_literature_catalog.csv")
    cnt=Counter(r["family"] for r in lib)
    assert len(lib)==68 and min(cnt.values())>=5 and len(cnt)==10
    c=rows(R/"P106_candidate_ranking.csv")
    assert len(c)==21 and all(r["admission"]=="EXCLUDED" for r in c)
    toy=read(D/"cpu_math_checks.json")
    assert toy["synthetic_schedules"]==24 and toy["shared_generator_counterexample"]
    local_links=[]
    for f in sorted([*R.glob("*.md"),OUT/"README.md"]):
        for target in re.findall(r"\]\(([^)]+)\)",f.read_text()):
            if target.startswith(("https:","http:","#")):continue
            candidate=f.parent/target.split("#")[0]
            generated={OUT/"SHA256SUMS",M/"delivery_verification.json"}
            if candidate.resolve() not in generated and not candidate.exists():
                local_links.append(dict(source=f.name,target=target))
    assert not local_links,local_links
    dump(M/"delivery_verification.json",dict(history_rows=len(hist),numbered_stages=len(all_ids),
         unresolved_stage_ids=["P23","P84"],literature_counts=cnt,candidates=len(c),admitted=0,
         funnel_source_sealed_matches=sum(r["check"]=="MATCH" for r in audit),funnel=incoming,
         local_links_checked=True,gpu_hours=0))

def main():
    cpu_ledger()
    source_identity()
    verify()
    files=sorted(f for f in OUT.rglob("*") if f.is_file() and f.name!="SHA256SUMS" and not f.is_symlink())
    (OUT/"SHA256SUMS").write_text("".join(f"{sha(f)}  {f.relative_to(OUT)}\n" for f in files))

if __name__=="__main__":main()

