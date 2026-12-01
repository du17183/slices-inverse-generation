"""Validate required P102 artifacts, verify historical inputs again, then seal outputs."""
import re
import socket
import sys
from common102 import *


def metrics(log):
    t=(H/"logs"/log).read_text()
    return dict(log=log,
        user_s=float(re.search(r"User time \(seconds\): ([\d.]+)",t).group(1)),
        sys_s=float(re.search(r"System time \(seconds\): ([\d.]+)",t).group(1)),
        wall=re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([\d:.]+)",t).group(1),
        rss_kib=int(re.search(r"Maximum resident set size \(kbytes\): (\d+)",t).group(1)),
        exit=int(re.search(r"Exit status: (\d+)",t).group(1)))

def resources():
    import numpy, scipy, sympy, sklearn
    stats=[metrics(x) for x in ("restore.log","rank.log","nullspace.log","c2_evidence.log","baselines.log")]
    assert all(r["exit"]==0 for r in stats)
    write(M/"P102_CPU_resource_ledger.json",dict(host=socket.gethostname(),gpu_hours=0,geometry_runs=0,model_forwards=0,
        numpy=numpy.__version__,scipy=scipy.__version__,sympy=sympy.__version__,sklearn=sklearn.__version__,
        threads_per_cpu_stage=1,successful_stages=stats,
        preserved_attempts=["restore_attempt_001.log","baselines_join_attempt_001.log","baselines_join_attempt_002.log"]))
    lines=[f"| {r['log']} | {r['wall']} | {r['user_s']+r['sys_s']:.2f} | {r['rss_kib']/1024:.1f} |" for r in stats]
    (R/"P102_compute_feasibility.md").write_text("""# P102 CPU 成本与实现复杂度

GPU 支出 0 GPU·h。历史仿射矩阵直接复用 NPZ，未大规模重算。预测基线为 CPU 小分类器。CPU 工作限每类进程单线程。峰值常驻内存按进程测量。

| CPU 阶段 | 墙钟 | CPU 秒 | 峰值 MiB |
|---|---:|---:|---:|
"""+ "\n".join(lines)+"""

单次商图合并的并查集摊销为 O(α(n)) 次整数势操作。整数环生成子群最多三维，可维护小 HNF 基并计入整数位长开销。本轮精确实现为回放保留生成元并批算 HNF/Smith，适合离线证书。若每个前缀用通用致密 SVD 重算矩阵，成本明显更高，且裸图只是重复计算 n−k。CST 的附加线性投影在宽 d、状态维 s 时增加 O(Tds) 乘加和 O(ds) 参数。辅助头亦是同阶。实际 GPU 开销未测。物理 Jacobian 的维护需新增观测及矩阵更新合同，当前无准入数据基础。

保留首次 D20000 元数据联接缺字段、以及已修复的 E3 审计键遗漏训练 Seed 的失败日志。修复后重新做 CPU 分析，冻结历史、划分公式、特征和判据均保持。

[账本](../manifests/P102_CPU_resource_ledger.json)
""")

def seal():
    required=("identifiability_definition","constraint_mathematics","199_graph_analysis","identifiability_predictive_validity",
       "c2_identifiability_comparison","supervision_validity","literature_review","candidate_algorithm_designs",
       "novelty_assessment","compute_feasibility","next_stage_recommendation","final_decision")
    assert all((R/f"P102_{x}.md").stat().st_size for x in required)
    assert len(rows(R/"P102_disconnected_graph_identifiability.csv"))==199
    assert len(rows(R/"P102_regression48_readonly.csv"))==48
    assert len(rows(M/"P102_structure_split_manifest.csv"))==15600
    assert len(rows(M/"P102_199_graph_manifest.csv"))==199
    assert len(rows(R/"P102_literature_catalog.csv"))==44
    assert all(x["decision"]=="STOP" for x in rows(R/"P102_candidate_ranking.csv"))
    checked=set()
    for q in rows(M/"P102_historical_data_manifest.csv"):
        f=Path(q["path"])
        if f not in checked:
            assert sha(f)==q["sha256"],f
            checked.add(f)
    for j in rows(M/"P102_199_graph_manifest.csv"):
        for path,ref in ((j["receipt"],j["receipt_sha256"]),(j["matrix_path"],j["matrix_sha256"])):
            f=Path(path)
            assert sha(f)==ref,f
            checked.add(f)
    for k,line in enumerate((M/"prereg.sha256").read_text().splitlines()):
        a,p=line.split("  ",1)
        assert sha(H/p)==a,p
    write(M/"P102_final_verification.json",dict(status="PASS",decision="STOP",historical_sources_verified=len(checked),
       record_counts=dict(graph_families=199,independent_regression_cases=48,generated_history=15600,training_audit=20000,literature=44),
       gpu_hours=0,candidates_admitted=0))
    paths=[p for p in sorted(H.rglob("*")) if p.is_file() and p.name!="SHA256SUMS" and "__pycache__" not in p.parts]
    out=H/"SHA256SUMS"
    out.write_text("".join(f"{sha(p)}  {p.relative_to(H)}\n" for p in paths))
    for line in out.read_text().splitlines():
        a,p=line.split("  ",1)
        assert sha(H/p)==a,p
    print("P102 PASS",len(paths),sha(out))

if __name__=="__main__":
    resources()
    seal()
