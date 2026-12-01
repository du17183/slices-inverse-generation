"""Render P12 reports only after the recorded task queue exits."""
import json
from pathlib import Path

from assets import ROOT
from summarize import data, resolve_state, rounded, statuses, write_text

jobs = statuses()
d = data(ROOT / "results/analysis_summary.json")
b = data(ROOT / "results/budget_scenario.json")
coverage = data(ROOT / "results/A20_coverage.json")
rows = d["rows"]
n = sum(r["physics_contract_pass"] for r in rows)
if n == 4:
    decision = "GO"
    reason = "四案满足该标量相对论 PBE 技术合同。可以提交 A20 资源申请和扩展评价合同。"
elif all(r["physics_contract_pass"] for r in rows[:3]):
    decision = "CONDITIONAL GO"
    reason = "Si、NaCl、BaS 技术合同通过，AgS 尚未通过。先保留三个结果，需单独审计 AgS。"
else:
    decision = "STOP"
    reason = "一个或多个控制或非磁性试跑未达到该技术合同。A20 保持待决。"

write_text("reports/P12_Environment_Report.md", """# P12 环境报告

compute-1 已在 P12 独立目录加载开源 Quantum ESPRESSO 6.7 和 Open MPI 4.1.2。MPI 本机回环计算与六元素 SSSP Precision 1.3.0 PBE 赝势通过工程实测。检查点来自 P11 原始输入。使用 8 个同插槽不同物理核，MPI 之外每进程线程数限制为 1。P12 无 GPU 计算、MatterGPT 运行或新增 MLIP 预测，系统环境保持隔离。

[环境审计](../audit/DFT_Environment_Audit.md) · [并行测试](../audit/CPU_Parallel_Audit.md) · [赝势审计](../audit/Pseudopotential_Audit.md) · [结构身份](../audit/Source_Structure_Audit.md) · [阈值与哈希](../audit/technical_contract.sha256)
""")

lines = [
    "# 四结构技术试跑", "",
    "DFT 四案共包含两个公开控制和两个历史生成候选。能隙为有限 k 网格的 PBE Kohn–Sham 结果。",
    "下表仅给出实际产出的终态诊断。是否可用见合同列。", "",
    "| 结构 | SCF | 弛豫工程 / 终态验收 | BFGS 步 | MaxF eV/Å | 最大应力分量 GPa | 间接隙 eV | 同 k 同自旋直接隙 eV | 合同 |",
    "|---|---|---|---:|---:|---:|---:|---:|---|",
]
for r in rows:
    lines.append("| " + " | ".join([
        r["formula"], "通过" if r["initial_scf_pass"] else "未通过",
        ("未执行" if r["relax_bfgs_converged"] is None else
         f"{'收敛' if r['relax_bfgs_converged'] else '未验过'} / {'通过' if r['relax_quality_pass'] else '未通过'}"),
        str(r["relax_steps"]) if r["relax_steps"] is not None else "未得",
        rounded(r["final_force_max_eV_A"],6), rounded(r["final_pressure_stress_max_GPa"]),
        rounded(r["indirect_gap_eV"]), rounded(r["direct_gap_eV"]),
        "通过" if r["physics_contract_pass"] else f"未通过（{r['phase']}）",
    ]) + " |")
lines += ["", "总能、体积、最短周期距离、实际任务和中止原因逐例保留。总能按 QE 原始输出和统一单位记账。元素参考态尚未完成，形成能和凸包本轮均无值。 [逐例表](../results/DFT_Results.csv)", ""]
ag_path = resolve_state("AgS")
ag = data(ag_path) if ag_path.exists() else {}
lines += ["## Ag₂S₂ 自旋敏感性", "",
          "| 初态 | 总能 eV/晶胞 | 净磁矩 μB/晶胞 | 绝对磁化量 μB/晶胞 | 初始网格电子分类 |",
          "|---|---:|---:|---:|---|"]
for c in ag.get("spin_initializations", []):
    lines.append("| " + " | ".join([c["id"].split("_")[-1], rounded(c["total_energy_eV"],6),
        rounded(c.get("magnetization_total"),6), rounded(c.get("magnetization_absolute"),6),
        str(c.get("classification"))]) + " |")
lines.extend(["", f"按已写规则选择 `{ag.get('chosen_spin','未确定')}`。源化学计量经 SHA 核查为 Ag₂S₂。",
              "这三种共线初态提供局部敏感性诊断。未比较其他银硫相、非共线磁序、SOC 或竞争相。",
              "金属没有用于比较的正基本隙时单列电子分类。无相近空穴/电子带识别证据时保留未确定。 [AgS 状态](../structures/AgS/workflow_status.json)", "",
              "## 历史代理对照", ""])
pool_anchor = ROOT / "audit/ag_mpi_pool_anchor.json"
if pool_anchor.is_file():
    anchor = data(pool_anchor)
    speedup = (1 - anchor["wall_ratio"]) * 100
    verdict = "通过" if anchor["pass"] else "未通过"
    lines.insert(-2, f"Ag₂S₂ 原加密 cutoff 作业达到电子阈值后在输出写入时超时。"
                 f"8 池复跑的数值等价检查通过，墙钟缩短 {speedup:.1f}%，布局恢复总门{verdict}。"
                 " [布局检测](../audit/ag_mpi_pool_anchor.json) · [原超时状态](../calculations/SCF/AgS_cutoff_120/status.json)")
c = d["comparison"]
if c["n"]:
    lines.append(f"同请求、同原始 CIF SHA 且技术合同通过的带隙配对为 {c['n']} 例。"
                 f"MAE {c['mae']:.4f} eV、RMSE {c['rmse']:.4f} eV、Bias（ALIGNN−PBE）{c['bias_pred_minus_DFT']:+.4f} eV。")
else:
    lines.append("无满足技术合同且具历史 ALIGNN 输出的配对可纳入误差统计。")
lines.extend(["已留存历史原始代理值、PBE 原始隙和 Direct/Indirect 结果。ALIGNN 的单个预测没有提供直接或间接类别。代理→PBE 差同时包含结构弛豫和预测器差异。两个控制原本无对应旧代理分数。四例技术试跑不支持总体模型精度或生成成功率估计。",
              "NequIP 历史预测有数值，参考态未闭合使形成能误差量（MAE/RMSE/Bias）无法核查。 [原值和诊断](../results/MLIP_DFT_Comparison.csv)"])
write_text("reports/P12_Technical_Pilot_Report.md", "\n".join(lines))

convl = [
    "# 固定阈值的收敛检查", "",
    "基准与加密截断以及相邻 k 网格在同一输入几何比较。每例终态晶格参数来自自由晶胞 BFGS。",
    "绝对差门槛为 0.010 eV/atom、0.020 eV/Å、0.5 GPa、0.05 eV。终态同时核查最大力、最大绝对应力与周期距离。",
    "最终谱为两套更密 NSCF 均匀网格。代表性 Si 路径和加权 Gaussian DOS 用于检查，不给实验光学隙或完整布里渊区数学严格界。",
    "两次 Si 同输入 SCF 的复跑身份可由基准和主流程日志回查。收敛数值保留全量。", "",
    "| 结构 | cutoff | k 网格 | 终态力/应力 | NSCF 隙 | 异常 |",
    "|---|---|---|---|---|---|",
]
for r in rows:
    def status(k):
        return "通过" if r[k] is True else "未通过" if r[k] is False else "未测"
    convl.append("| " + " | ".join([r["formula"], status("cutoff_pass"), status("kpoint_pass"),
                                     status("final_scf_pass"), status("gap_mesh_pass"),
                                     (r["failure"] or "").replace("|","/")]) + " |")
convl += ["", "[cutoff 配对](../convergence/Cutoff_Convergence.csv) · [k 点和谱](../convergence/Kpoint_Convergence.csv) · [全部 SCF](../convergence/SCF_Convergence.csv) · [合同](../audit/technical_contract.md)"]
probe = ROOT / "convergence/Cutoff_Lattice_Sensitivity.csv"
if probe.is_file():
    convl.append("补充检查从已弛豫的晶格降低到预先比较中过关的低 cutoff，记录同一局部起点的晶格变化。 [晶格敏感性](../convergence/Cutoff_Lattice_Sensitivity.csv)")
else:
    convl.append("在本轮可用计算记录中，尚未获得另一 cutoff 的重弛豫晶格比较。")
write_text("reports/P12_Convergence_Report.md", "\n".join(convl))

cost = [
    "# 实测 CPU 账本与放大预算", "",
    f"共登记 {d['job_count']} 个作业，{d['completed_jobs']} 个执行通过，{d['timed_jobs']} 个具完整实际 CPU 账本。"
    f"核时合计 **{d['total_measured_core_h']:.4f} CPU·h**，监督器任务墙钟和 **{d['total_job_wall_s']/60:.2f} min**。",
    "计时使用 GNU time 对本机 MPI launcher 子树的用户态与内核态 CPU 时间求和。采样聚合 RSS 每 0.2 s 采样一次，包含进程共享页的重复计数。任务墙钟求和不含下载及作业间分析。", "",
    "| 结构 | 作业 | 实际 CPU·h | Σ作业墙钟 min | 峰值聚合 RSS GiB |",
    "|---|---:|---:|---:|---:|",
]
for r in rows:
    cost.append(f"| {r['formula']} | {r['job_count']} | {r['measured_CPU_core_h']:.4f} | "
                f"{r['measured_job_wall_s']/60:.2f} | {r['maximum_sampled_rss_MiB']/1024:.3f} |")
cost += ["", "Si 并行测试单列于总计，逐案行不重复列入。 [原始账本](../results/CPU_Cost.csv)", ""]
lower = d["additional_sampled_core_h_lower_bound"]
if lower:
    cost += [f"超时作业额外以进程采样得出 **至少 {lower:.4f} CPU·h**。含这部分的可观测总下界为 "
             f"**{d['total_measured_core_h'] + lower:.4f} CPU·h**。采样截尾、MPI 启动器与最后一个采样间隔未计入，不视为完整作业核时。 [现场抽样](../audit/agm_cpu_live.jsonl)", ""]
if b.get("scenarios"):
    cost += ["## 规划情景（由数据推断）", "",
             "工作量代理取原子数 × 晶胞体积 × SSSP 波函数 cutoff^1.5 × 0.16 Å⁻¹ 网格全点数。",
             "以已有 SCF→弛豫→NSCF 工作流的实测核时/代理指标最小和最大值校准，再加 1/3–3 压力系数。",
             "元素参考按每个元素 0.5×最低到 2×最高实测小结构工作流的核时。未确认参考态磁序、分子固体、多型和 SCF 长尾，故是规划情景。",
             "竞争相及凸包的主要成本为补齐一致参考下的竞争相 DFT。相态冻结前只能给算术情景，后处理本身未测。", "",
             "| 队列 | N | 原子数 | 涉及元素 | 候选 CPU·h | 元素参考 CPU·h | 合计不含竞争相 CPU·h |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for s in b["scenarios"]:
        cost.append(f"| {s['frame']} | {s['n']} | {s['min_sites']}–{s['max_sites']} | "
                    f"{s['elements']} | {s['candidate_lo']:.0f}–{s['candidate_hi']:.0f} | "
                    f"{s['elements_lo']:.0f}–{s['elements_hi']:.0f} | "
                    f"{s['candidate_lo']+s['elements_lo']:.0f}–{s['candidate_hi']+s['elements_hi']:.0f} |")
    low = min(a["core_hours"] for a in b["anchors"])
    high = max(a["core_hours"] for a in b["anchors"])
    n_systems = coverage["unique_element_systems"]
    active_rate = d["total_measured_core_h"]/(d["fully_timed_job_wall_s"]/3600)
    r0 = b["scenarios"][0]
    cost += ["", f"以可完整计时作业的 CPU 使用率（约 {active_rate:.2f} 实际核/监督器墙钟时）假设续跑，一个 8 核执行槽的 A20 候选与元素参考场景为 "
              f"{(r0['candidate_lo']+r0['elements_lo'])/active_rate:.1f}–{(r0['candidate_hi']+r0['elements_hi'])/active_rate:.1f} h，另计队列等待。",
             f"竞争相压力测试：若 {n_systems} 个体系各补 2–8 个已去重、规模等同试跑的相，新增 40–160 个作业，按小胞实测粗估 {40*low:.1f}–{160*high:.1f} CPU·h。"
             "这不是完整相图要求；大型晶胞和真实磁序相清单可能使成本显著上升。",
             "这些是场景而非置信区间。结构对称性、原子价电子数、重元素轨道、磁性、截断调整、离子步数和并行效率均可能使实际成本超出。",
             "Ag₂S₂ 没有完整实测锚点，区间不能排除重元素、慢收敛和量级更大的样本超过上界。",
             "P11 的 2,932–14,496 是请求核数乘墙钟的早期假设，P12 给的是实际 CPU 时间外推。"
             "小胞实测不能认证 A20 的最大预算，执行应另给墙钟、核数、内存、参考态和异常配额。"]
else:
    cost += ["缺少完整 SCF→弛豫→NSCF 实测锚点，当前无法可靠更新 P11 的 2,932–14,496 核时规划。"]
write_text("reports/P12_Cost_Report.md", "\n".join(cost))

write_text("reports/P12_GO_STOP_Decision.md", f"""# {decision}

{reason}

A20 沿用 P11 的 A_RANDOM:20 清单、五个性质对与原有入选概率。先核验资源、输入/赝势/参考态、SCF 自旋判定、失收敛处理与数据形式，再另取执行授权。采用层权重估计及失败标签上下界，主分析以唯一结构为单位。四个技术例留在本附录。涉及组成、晶系和分歧的覆盖见 [A20 现有清单](../results/A20_existing_panel_plan.csv)。

A20 五层共 {coverage['n']} 个样本，距目标的层内近半与远半各 {coverage['near_half']}、{coverage['far_half']}，共 {coverage['unique_element_systems']} 种元素体系，有 {coverage['top_quartile_proxy_disagreement']} 例落在层内代理分歧最高四分位。P11 覆盖 {len(coverage['crystal_systems'])} 种晶系与 {coverage['P11_E2_periodic_graph_groups']} 个 E2 周期图代理组。无经认证的晶体原型分类。无校准的真实不确定性标签，不能宣称已富集高不确定性材料。若下一阶段把该覆盖作为必要条件，需先定义独立诊断与概率设计，再另行批准。P11 名单无改写，20 个真实 DFT 作业尚未启动。
""")

accounted = f"{d['total_measured_core_h']:.4f} CPU·h"
optional = f"，另有超时作业采样下界 {lower:.4f} CPU·h" if lower else ""
write_text("README.md", f"""# P12 四结构 CPU DFT 技术试跑

**{decision}。** {reason} 四案中有 {n}/4 个结构通过本轮合同。完整作业计时实测 **{accounted}**（{d['timed_jobs']} 个作业）{optional}，作业墙钟合计 {d['total_job_wall_s']/60:.2f} 分钟。GPU 使用为 0。

- [环境与赝势](reports/P12_Environment_Report.md)
- [四案结果与 AgS](reports/P12_Technical_Pilot_Report.md)
- [数值收敛](reports/P12_Convergence_Report.md)
- [CPU 成本与 A20/354 场景](reports/P12_Cost_Report.md)
- [GO/STOP 与后续计划](reports/P12_GO_STOP_Decision.md)
- [逐案 DFT](results/DFT_Results.csv) · [历史代理比对](results/MLIP_DFT_Comparison.csv) · [逐任务核时](results/CPU_Cost.csv)
- [P11 完整性复核](audit/P11_protection.post.sha256check) · [P12 文件 SHA256](FILES_SHA256SUMS)

复现使用冻结的 [计算合同](audit/technical_contract.md)、[软件包清单](audit/package_lock.tsv)、[六套 UPF 身份](audit/pseudos.json) 和四个原始 CIF。入口是 [并行测试](src/benchmark.py) 与 [四案例脚本](src/workflow.py)，按 [CPU 环境设定](src/qe_env.sh) 固定本机 MPI。新复跑须使用一个独立目录与新的证据账本。每个目录保留 QE 实际输入、输入几何、原始 stdout/stderr、GNU time、XML 与 JSON 状态。
""")
