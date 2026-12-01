# GA-SRM P57-B · Seed42

**STOP。预注册联合门未通过，关闭 P58。** compute-2 物理 GPU 0 共 1562.75 秒，0.434097 GPU·h。

| 对照 | 长V Top-1 pp | NLL 优势 | 超长V pp | 全部V pp | 完整边 pp |
| --- | --- | --- | --- | --- | --- |
| A2 | +0.55 [-0.23, +1.32] | -0.0112 [-0.0219, -0.000008] | +1.23 [-3.03, +4.59] | +0.17 [-0.15, +0.49] | +0.12 [-0.15, +0.40] |
| A1 | +1.01 [+0.08, +1.94] | -0.0037 [-0.0195, 0.0112] | +0.62 [-1.61, +2.46] | +0.34 [+0.01, +0.67] | +0.26 [-0.05, +0.57] |
| A4 | +0.05 [+0.00, +0.17] | 0.000311 [-0.000504, 0.0012] | +0.00 [+0.00, +0.00] | +0.02 [-0.03, +0.07] | +0.01 [+0.00, +0.03] |
| A0 | -0.60 [-2.53, +1.32] | 0.0144 [-0.0719, 0.0957] | +4.94 [-6.57, +16.00] | +0.01 [-0.76, +0.78] | +0.48 [-0.09, +1.08] |
| W3 | -0.10 [-2.07, +1.86] | 0.1354 [0.0369, 0.2253] | +4.32 [-2.05, +12.70] | +0.02 [-0.64, +0.71] | +0.15 [-0.37, +0.68] |

| 解码与对照 | 合理唯一 pp | 训练外合理唯一 pp | 几何比 | 吞吐比 |
| --- | --- | --- | --- | --- |
| C0:A2 | +0.00 [-4.60, +4.60] | -0.80 [-5.60, +3.80] | 1.020 | 0.975 |
| C0:A1 | +1.60 [-2.80, +6.00] | +0.40 [-3.80, +4.80] | 0.996 | 1.065 |
| C0:A4 | -0.40 [-1.40, +0.60] | -0.40 [-1.40, +0.60] | 1.005 | 0.918 |
| C0:A0 | +1.40 [-4.00, +7.00] | +0.40 [-4.81, +5.60] | 0.978 | 0.749 |
| C0:W3 | +1.60 [-4.60, +8.00] | +3.00 [-3.20, +9.40] | 0.958 | 0.781 |
| C2:A2 | -0.40 [-2.60, +1.60] | -1.00 [-3.20, +1.20] | 1.026 | 1.003 |
| C2:A1 | -0.40 [-2.80, +2.00] | -1.40 [-4.20, +1.60] | 1.024 | 0.928 |
| C2:A4 | +0.40 [+0.00, +1.00] | +0.40 [+0.00, +1.00] | 1.000 | 1.241 |
| C2:A0 | -0.80 [-3.60, +2.00] | -1.60 [-5.80, +2.40] | 0.993 | 0.786 |
| C2:W3 | +2.40 [+0.00, +5.00] | +4.00 [+0.40, +7.80] | 0.989 | 0.948 |

[判定](reports/P57B_decision.md) · [SHA256](SHA256SUMS) · [输入锁](manifests/frozen.json) · [资源](logs/gpu_invocation.json)

## 交付物

- [P57B_historical_audit.md](reports/P57B_historical_audit.md)
- [P57B_architecture_freeze.md](reports/P57B_architecture_freeze.md)
- [P57B_initialization_audit.md](reports/P57B_initialization_audit.md)
- [P57B_training_budget.md](reports/P57B_training_budget.md)
- [P57B_training_configuration.md](reports/P57B_training_configuration.md)
- [P57B_preregistered_analysis.md](reports/P57B_preregistered_analysis.md)
- [P57B_training_results.md](reports/P57B_training_results.md)
- [P57B_long_range_reference_results.md](reports/P57B_long_range_reference_results.md)
- [P57B_endpoint_prediction_results.md](reports/P57B_endpoint_prediction_results.md)
- [P57B_structural_event_results.md](reports/P57B_structural_event_results.md)
- [P57B_generation_results.md](reports/P57B_generation_results.md)
- [P57B_diversity_novelty_analysis.md](reports/P57B_diversity_novelty_analysis.md)
- [P57B_property_control_analysis.md](reports/P57B_property_control_analysis.md)
- [P57B_training_efficiency.md](reports/P57B_training_efficiency.md)
- [P57B_inference_efficiency.md](reports/P57B_inference_efficiency.md)
- [P57B_memory_scaling.md](reports/P57B_memory_scaling.md)
- [P57B_novelty_audit.md](reports/P57B_novelty_audit.md)
- [P57B_decision.md](reports/P57B_decision.md)
- [P57B_experiment_summary.csv](reports/P57B_experiment_summary.csv)

本阶段不写入父阶段。开销、数据及原始样本和失败保留在本目录。复现应从原预注册新建目录和资源审批开始，以免覆盖本次结果。P57-A 封存代码详见 [原文](../reports/P57A_architecture_implementation.md) 和 [原预注册草案](../reports/P57B_training_preregister.md)。
