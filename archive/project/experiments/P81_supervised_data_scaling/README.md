# P81 · MatterGPT 真实监督数据规模实验

从同一发布快照恢复 22,821 个外部双标签结构，最终有 24,522 个可训练结构。规模为 1847, 5000, 10000, 20000，每档均完成 MLE 和 K2。正式独立评价有 9 套实际配置，每个逻辑臂 500 个配对请求。窗口 −1.00±0.35 eV/atom。

compute-2 GPU [0, 5, 7] 任务累计 0.87525 GPU·h，含基准、训练和生成。各卡计时求和。GPU0 负责训练与主测试，GPU5、GPU7 分别负责等预算和条件响应生成。使用一个训练 Seed。ALIGNN 与 P0 为代理评价，来源标签来自经身份认证的 CDVAE MP-20 发布。

## 核心交付

- [1,847 条来源核验](reports/P81_original_1847_data_audit.md)
- [公开数据资产](reports/P81_public_dataset_availability.md)
- [真实标签重接](reports/P81_real_label_recovery.md)
- [冻结实验协议](reports/P81_data_scaling_protocol.md)
- [嵌套训练集](reports/P81_data_scaling_audit.md)
- [训练学习曲线与时钟](reports/P81_training_results.md)
- [正式生成与等预算](reports/P81_generation_results.md)
- [规模曲线与微调退化](reports/P81_scaling_and_retention_analysis.md)
- [裁决和 22 个问题](reports/P81_final_decision.md)

- [主结果与等预算 CSV](reports/P81_experiment_summary.csv) · [学习曲线 CSV](reports/P81_learning_curves.csv)
- [规模曲线 PDF](figures/P81_scaling.pdf) · [图表源数据](figures/P81_scaling_source.csv)
- [监督数据全部行](manifests/P81_supervised_data_manifest.csv) · [嵌套划分](manifests/P81_nested_splits.json)
- [完整报表校验](manifests/integrity_receipt.json) · [GPU 账本](logs/gpu_budget.json) · [运行时源码身份](manifests/frozen_runtime_identities.json)
- [并行设备安排](reports/P81_device_amendment.md) · [设备释放](logs/final_device_contexts.txt) · [SHA256SUMS](SHA256SUMS)

四阶段各自保存了生成请求、原始 Token 与 SLICES、重构状态及 CIF、代理预测、E2/E3 匹配、组成响应和 Bootstrap。模型训练顺序、保护样本排除原因和可核验来源包含在对应清单中。
