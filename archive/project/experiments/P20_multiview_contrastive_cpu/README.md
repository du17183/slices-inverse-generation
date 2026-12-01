# P20 · SLICES 等价多视图与对比学习 CPU 可行性

P20 使用冻结训练和开发验证结构，先从原 CIF 运行官方随机序列化，然后依次核对词表、周期图、三维重构、原结构匹配与两两端点匹配。每组的两条认证视图进入冻结 M1 的表征对照。全模型训练和条件生成不属于本轮测量。结果按原 Crystal Group ID 汇总。

## 交付

| 文件 | 内容 |
| --- | --- |
| [P20_dataset_scale_audit.md](reports/P20_dataset_scale_audit.md) | 实际数据分母、组成与目标密度、Alex-20 数据获取回执 |
| [P20_slices_equivalence_analysis.md](reports/P20_slices_equivalence_analysis.md) | SLICES 源码、周期图等价、重构与匹配合同 |
| [P20_augmentation_statistics.md](reports/P20_augmentation_statistics.md) | 视图数、重排、重复、失败和三维匹配率 |
| [P20_contrastive_method_review.md](reports/P20_contrastive_method_review.md) | 分子多视图论文、实现、权重及迁移边界 |
| [P20_frozen_representation_probe.md](reports/P20_frozen_representation_probe.md) | M1 表示、Mean/EOS 检索、对照与性质探针 |
| [P20_algorithm_candidates.md](reports/P20_algorithm_candidates.md) | 五条方向与两个优先 CPU 首检 |
| [P20_decision.md](reports/P20_decision.md) | GPU 放行判据及结论 |
| [P20_experiment_summary.csv](reports/P20_experiment_summary.csv) | 数据与增广分母、各种子逐指标和组级区间 |

## 证据与复核

[判据及预注册 SHA](configs/design.sha256) · [视图/合格正对](data/pair_manifest.json) · [原始解码记录索引](reports/P20_augmentation_statistics.md) · [模型与嵌入 SHA](data/embedding_manifest.json) · [历史校验](logs/historical_integrity.log) · [本轮 SHA256](SHA256SUMS)

新文件均在本目录。现有 v4 源码和原始数据只读，测试仅核对历史划分文件的身份与行数。正式运行以本目录的 CPU 环境脚本与代码为入口。首次数据审计、首次 M1 提取的兼容性错误均留存，经本目录内修复后继续。结构数据、失败与所有探针种子都入档。
