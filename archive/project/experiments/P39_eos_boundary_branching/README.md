# P39 EOS Boundary Branching Decoding

**STOP。** 训练 Seed 42，128 个新的独立父前缀，1,024 条端点。B2−B1 配对距离 +0.024 [+0.009, +0.039]，合理唯一 213 对 188，等量几何差 +0.0054。持卡 0.03433 GPU·h。Stage 的后续状态与计算边界见决策。

| 交付 | 路径 |
| --- | --- |
| 主结果 | [Pilot](reports/P39_pilot_results.md) · [判定](reports/P39_decision.md) · [结果 CSV](reports/P39_experiment_summary.csv) |
| 工程与前缀 | [状态机](reports/P39_eos_state_audit.md) · [CPU](reports/P39_cpu_implementation_audit.md) · [新父前缀](reports/P39_prefix_cohort_audit.md) · [概率](reports/P39_branch_probability_audit.md) |
| 科学评价 | [配对](reports/P39_paired_branch_comparison.md) · [整体几何](reports/P39_geometric_diversity_analysis.md) · [结构护栏](reports/P39_structure_validity_analysis.md) · [新颖性](reports/P39_novelty_analysis.md) |
| 成本与定位 | [吞吐与预算](reports/P39_throughput_analysis.md) · [算法新颖性](reports/P39_novelty_audit.md) |
| 原始记录 | [逐请求](data/pilot_v1_s42_per_endpoint.csv) · [原始端点](runs/pilot_v1_s42) · [机器统计](data/pilot_v1_s42_analysis.json) · [验收](data/artifact_validation.json) · [SHA256](SHA256SUMS) |

[冻结章程](config/prereg.md) · [原始用户协议](config/user_protocol.md) · [先验 SHA](config/prereg_SHA256)。权重和 C2 采样规则从 P30 复用。所有回答限于本地开发数据和冻结后端。采用 `source src/env.sh` 进入已有环境，命令顺序为 `cpu39.py`、`launch.sh` 和 `reconstruct39.py`、`analyze39.py`、`reports39.py`、`verify39.py`。GPU 入口固定空闲 compute-1 GPU3，CPU 任务使用空 CUDA 设备设置。
