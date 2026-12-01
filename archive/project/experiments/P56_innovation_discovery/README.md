# P56 · MatterGPT 第二算法方向筛选

**CONDITIONAL GO。A5 进入生产接入的准备阶段，P57 正式 Pilot 暂缓。** 截至 2026-11-25，本轮提出 11 个候选并完成三类 CPU 首检。仍未确立论文的第二核心算法。

| 路线 | 判定 | 决定所依据的结果 |
| --- | --- | --- |
| A5 语法寻址的 SSM 残差记忆 | CPU 接入 PASS，生产门 BLOCKED | 原 51,370,496 参数 MatterGPT 检查点严格加载。三个已存 70 Token 前缀上，关闭适配器后 logits 逐位相同，开启后的尾部扰动不改变更早输出。留出 U/V 端点引用中 21.19% 的跨度超过 128 Token。H20 内核、组合缓存和真实吞吐尚待认证。 |
| C1 双预算瓶颈调度 | 备选，强基线门 FAIL | 3,000 个历史请求离线回放。C2 主预算为半数历史重构服务秒数，复杂风险排序比 FIFO 多 288 个合理唯一端点，比简单成本排序只多 1 个，95% CI [−14, +18]。实际并行吞吐和 GPU 时间收益未知。 |
| B 局部结构表征 | 数据门 FAIL | 64 个整数变换用例通过。第 8 条边的真实留出对齐为 3/872，其中唯一映射 0，同组成硬负例 0。未拟合表示探针。 |

A5 在已声明节点到端点预测之间增加一条因果寻址通路。C1 研究推理与重构的预算分配。A5 排名 74/100，C1 为 69/100，分数用于确定调查顺序。作为论文表述，C2 保留为第一算法候选，标准 K=2 MTP 保留为训练对照。

## 交付索引

- 历史证据 [审计](reports/P56_historical_research_audit.md) · [失败机制库](reports/P56_failed_mechanism_database.md) · [机会图](reports/P56_research_opportunity_map.md)
- 混合架构 [文献](reports/P56_hybrid_ssm_literature.md) · [生产源码](reports/P56_mamba2_source_audit.md) · [候选](reports/P56_hybrid_architecture_candidates.md) · [CPU](reports/P56_hybrid_cpu_feasibility.md) · [去重](reports/P56_hybrid_novelty_audit.md)
- 结构表征 [文献](reports/P56_structured_representation_literature.md) · [候选](reports/P56_representation_candidates.md) · [CPU](reports/P56_representation_cpu_feasibility.md) · [去重](reports/P56_representation_novelty_audit.md)
- 自适应推理 [文献](reports/P56_adaptive_inference_literature.md) · [候选](reports/P56_adaptive_search_candidates.md) · [回放及去重](reports/P56_adaptive_search_novelty_audit.md)
- 决策 [CPU 总表](reports/P56_cpu_feasibility_summary.md) · [11 项排序](reports/P56_candidate_ranking.md) · [论文定位](reports/P56_thesis_innovation_positioning.md) · [P57 预注册草案](reports/P56_P57_execution_plan.md) · [最终判定](reports/P56_decision.md) · [实验 CSV](reports/P56_experiment_summary.csv)

## 证据与复核

- [原始任务](protocol.md) · [分析锁](cpu_validation/analysis_lock.md) · [锁 SHA256](cpu_validation/analysis_lock.sha256)。门槛、分组、主预算、评分权重先于 CPU 结果。
- [历史文件清单](historical_audit/input_manifest.csv) 摘录 41 个可定位阶段号。P23 未发现单独目录。直接计算读取的权重、队列和数值档案另见 [输入哈希表](historical_audit/frozen_compute_inputs.csv)。
- [上游代码与日期](literature/source_manifest.json) · [Mamba 源码](literature/sources/mamba/) · [P57 对照收据](candidate_ranking/P57_comparator_receipts.json)。收据中 W3、MLE 和 K=2 的起点、种子、更新数、9,266,069 个输入 Token 和批顺序一致。未来端点采用一张新锁定的共同请求表。
- [CPU 预检](logs/preflight.log) · [依赖](logs/dependencies.log) · [完整性复查](logs/integrity.log) · [SHA256 清单](SHA256SUMS)。初次上游请求 403 和首次表征报告汇总错误的日志均保留。
- CPU 数值检查在 compute-2 运行。上游源码快照及历史档案整理使用两台主机共用的挂载盘。本轮实际 0 GPU·h，无新 SLICES、无 MatterGPT 训练、无 DFT。SHA256 清单覆盖交付件，运行时缓存不计入。

CPU 复跑使用项目既有环境。在 compute-2 上从本目录运行：

```bash
source src/env.sh
"$P56_PY" src/hybrid.py
"$P56_PY" src/attachment.py
"$P56_PY" src/representation.py
"$P56_PY" src/adaptive.py
PYTHONDONTWRITEBYTECODE=1 python3 src/reports.py
PYTHONDONTWRITEBYTECODE=1 python3 src/verify.py
```
