# P36 结构约束教师蒸馏

**STOP_AFTER_PILOT。** Soft KD 降低了固定前缀上的非法 Token 概率，但未提高 C0 合理唯一产出。严格等 GPU 时间的辅助对照未通过。 seed 42 的冻结 Teacher 生成 336 条请求，得到 328 条 D1 和 314 条 D2，两个留出结构命中已排除。K1–K4 分别完成 200 次和 270,340 个真实监督词，每个模型在 C0 和 C2 分别评价 96 条。GPU 用量 0.07677 GPU·h，作业已释放 GPU3。43/44 只有权重核验和已有前缀校准。

| 内容 | 交付 |
| --- | --- |
| 总决策 | [最终判定](reports/P36_decision.md) · [机器门禁](data/decision.json) · [原始协议](config/user_protocol.md) · [预写判据](config/gates.md) |
| 教师与身份 | [初始化与数据](reports/P36_initialization_and_data_audit.md) · [候选分层](reports/P36_teacher_data_audit.md) · [教师概率核对](reports/P36_teacher_distribution_audit.md) |
| 方法 | [Soft KD 定义和证明](reports/P36_soft_distillation_design.md) · [相关工作](reports/P36_novelty_audit.md) |
| 对照 | [Hard KD](reports/P36_hard_distillation_results.md) · [Soft KD](reports/P36_soft_distillation_results.md) · [学生概率迁移](reports/P36_student_constraint_transfer.md) |
| 生成 | [C0/C2 完整表](reports/P36_C0_C2_generation_results.md) · [多样性](reports/P36_diversity_analysis.md) · [逐臂 CSV](reports/P36_experiment_summary.csv) |
| 成本与置信度 | [等预算](reports/P36_equal_compute_analysis.md) · [Adaptive KD](reports/P36_adaptive_kd_feasibility.md) · [可靠性图](figures/reliability.pdf) · [图的口径](figures/README.md) |

候选、概率和 C2 mask 见 [教师批索引](runs/teacher/probability_manifest.csv) 与 [训练资格](data/teacher_candidate_manifest.json)。四套学生权重、生成 SLICES 和 SLI2Cry 结构见 [pilot](runs/pilot/)。训练回执关联统一的初始权重 SHA、每步样本、目标数及各步权重。各臂 fixed 目录有逐 Token 概率和真值。有固定条件组的统计见 [结构配对](data/generation_contrasts.json) 与 [概率区间](data/prefix_contrasts.json)。[输入 SHA](data/source_SHA256.csv) · [结果自查](data/artifact_validation.json) · [输出 SHA256](SHA256SUMS)。

## 运行顺序

使用实验目录的 src/env.sh 和锁定原生环境。依次执行 CPU 前置审计 preflight36.py、单卡教师 teacher36.py、CPU 概率与身份审计 labels36.py、训练表核验 finalize_schedule36.py、同卡学生 student36.py、CPU 重构 eval36.py、统计 stats36.py、报告 reports36.py、产物验证 verify36.py。历史 checkpoints 由原路径的 SHA 绑定。GPU 入口需要宿主机给出同一 H20 UUID 并通过空闲、预算和身份检查。报告消费完成的作业退出码与落盘证据。

校准报告写盘缺导入后从原缓存重算。CPU 重构子进程在源路径顺序修正后重新导入，第一次失败时未生成结构评价结果。两次错误均留档，GPU 教师概率带未重做。一个与冻结条件桶不一致的训练表草稿在 GPU 学生启动前保留并弃用，实际使用按预写退阶规则的晶系匹配表。
