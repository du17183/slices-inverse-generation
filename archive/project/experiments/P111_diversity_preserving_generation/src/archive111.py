"""Assemble the entry index and SHA256 evidence inventory."""
from io111 import *
import sys

def inventory():
    return sorted(p for p in H.rglob("*") if p.is_file() and p.name not in {"SHA256SUMS","SHA256SUMS.tmp","archive.log"} and
                   all(q not in {"__pycache__",".pytest_cache"} for q in p.parts) and
                   not p.is_relative_to(L/"cache") and not p.is_relative_to(L/"home") and not p.is_relative_to(L/"tmp"))

def main():
    verify=read(M/"delivery_verification.json")
    decision=read(M/"decision.json")
    report=read(D/"test"/"report_matrix.json")
    remarks=read(M/"C0_result.json")["remark"] if (M/"C0_result.json").exists() else "见支线执行证据。"
    review=(
      f"# P111 多样性保持约束生成\n\n"
      f"**{decision['decision']}**。用 {report['test_targets']} 个独立固定组成目标、{report['blocks']} 个目标×推理随机流块，"
      f"在同一 C2 候选池比较质量排序、MMR 和 MaxMin。正式主试验 {verify['stages']['test']['requests']} 个真实生成请求。"
      f"全项目持卡 **{verify['gpu_h']:.6f} GPU·h**，包括已产生的独立支线成本。\n\n"
      f"每目标输入中冻结原子组成，C2 的其他生成规则不变。三个随机流共用一个冻结 checkpoint，不提供跨训练种子证据。"
      f"形成能和带隙采用 ALIGNN 代理，带隙是离线参考。\n\n"
      f"{remarks}\n\n"
      "## 报告与证据\n\n")
    pages=[
      ("历史审计","Historical_Audit"),("指标协议","Metric_Protocol"),("实验协议","Experiment_Protocol"),("Pilot 与校准","Pilot_Results"),
      ("候选选择与配对结果","Candidate_Selection_Results"),("几何多样性","Diversity_Analysis"),("属性与质量","Quality_Analysis"),
      ("成本与 Pareto","Pareto_Analysis"),("裁决","GO_STOP_Decision")]
    for label,k in pages:review+=f"- [{label}](reports/P111_{k}.md)\n"
    review+=(
      "- [正式原始台账](data/test/generated.json) · [候选指纹](data/test/fingerprints.npz) · [重构记录与 CIF 索引](data/test/evaluation/work/endpoint_records.json)\n"
      "- [完整候选排序](data/test/selection_ledger.csv) · [配对统计](data/test/paired_effects.csv) · [生成与卡时凭据](manifests/)\n"
      "- [独立 C0 协议](manifests/C0_protocol.md) · [C0 支线结果](reports/P111_C0_Confirmation.md)\n"
      "- [身份与资源验收](manifests/delivery_verification.json) · [全文件校验清单](SHA256SUMS)\n\n"
      "在本目录运行如下即可只读核对文件。统计脚本读取已生成原始账本。\n\n"
      '```bash\nsha256sum -c SHA256SUMS\nexport P111_RUNTIME="$PWD/src/runtime.sh"\nsource "$P111_RUNTIME"\nOPENBLAS_NUM_THREADS=1 "$PY111" -B src/stats111.py\n```\n\n'
      "校验清单含原始结构、属性与失败日志，排除可重建的进程缓存和校验清单自身。"
      "统计脚本复算会重新写入新实验目录的分析产物。\n")
    (H/"README.md").write_text(review)
    tmp=H/"SHA256SUMS.tmp"
    entries=inventory()
    with tmp.open("w") as stream:
        for p in entries:stream.write(f"{sha(p)}  {p.relative_to(H)}\n")
    tmp.replace(H/"SHA256SUMS")
    print(dict(files=len(entries),sha256=sha(H/"SHA256SUMS"),decision=decision["decision"]))
if __name__=="__main__":main()
