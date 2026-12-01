# P99 PRA 合法端点概率质量审计

**LEVEL C / BLOCKED_INSUFFICIENT_HISTORICAL_LOGITS。** P92/P93 的 15 份历史端点 NPZ 保留了节点/Token 映射、C2 掩码、标量 Gate 及 PRA 的裸指针完整分布。完整词表候选分布缺失。固定质量混合、α 选择和留出实验均止于准入门。

在 P93 三 Seed 的 **V** 端点，原词表合法质量相对对应基线小幅提高，PRA-MLE 为 **+0.170 pp**，Seed 95% CI **[−0.061,+0.400]**，PRA-K2 为 **+0.261 pp**，区间 **[+0.157,+0.365]**。这与端点内排序可以分开。同权重同位置的裸指针 V 条件 NLL 约 **2.84–2.85**，原词表约 **1.32–1.35**，三 Seed 均为裸指针更差。U 有 6,714/15,788 个位置的 C2 支持仍含非端点，合法端点总质量只能给上下界。**不放行 P100，也不据此改 P98 的论文结论。**

## 交付

| 项目 | 文件 |
|---|---|
| 数据准入 | [表一](reports/P99_data_admission.md) · [资产清单](reports/P99_offline_artifact_inventory.csv) |
| 计算合同 | [概率空间](reports/P99_legal_endpoint_probability_definition.md) · [节点映射](reports/P99_node_identity_mapping.md) · [固定质量和不可识别性](reports/P99_fixed_mass_mixing.md) |
| 质量与分层 | [表二、四、五](reports/P99_legal_mass_distribution.md) · [质量 CSV](reports/P99_legal_mass_results.csv) · [距离](reports/P99_distance_stratification.csv) · [候选数](reports/P99_candidate_count_stratification.csv) · [Seed 差值](reports/P99_seed_level_results.csv) |
| 排序与置信度 | [表三](reports/P99_endpoint_ranking_results.md) · [排序 CSV](reports/P99_endpoint_ranking_results.csv) · [校准诊断](reports/P99_endpoint_calibration.md) · [置信度图](reports/P99_pointer_reliability.png) |
| 报告 | [节点身份误差](reports/P99_node_identity_probability_analysis.md) · [模型臂](reports/P99_model_arm_comparison.md) · [α 准入](reports/P99_alpha_selection_and_validation.md) · [文献与原创性](reports/P99_algorithmic_novelty_assessment.md) · [下一阶段](reports/P99_next_stage_recommendation.md) |
| 最终裁决 | [表六与 20 问](reports/P99_final_decision.md) |
| 可复核性 | [CPU 资源](manifests/cpu_preflight.txt) · [分析用量](manifests/runtime.json) · [统计配置](manifests/analysis_config.json) · [输入 SHA](manifests/input_sha256.csv) · [逐位置映射](manifests/endpoint_identity_mapping.csv.gz) · [输出 SHA](SHA256SUMS) |

分析在 **compute-2** 上使用项目现有 NumPy，0 GPU·h、0 模型加载/前向、0 生成、0 训练、0 重构和代理评价。按附件仅用 nvidia-smi 读取资源状态。历史 checkpoint 只读字节计算 SHA。若复跑，先从 P99 目录设置 CUDA_VISIBLE_DEVICES 为空、PYTHONDONTWRITEBYTECODE=1、OPENBLAS_NUM_THREADS=1、OMP_NUM_THREADS=1，再用项目环境 Python -B 依次运行 [audit99.py](src/audit99.py)、[report99.py](src/report99.py)、[reliability99.py](src/reliability99.py) 与 [verify99.py](src/verify99.py)。制图时将 MPLCONFIGDIR 指向 P99 内的目录。
