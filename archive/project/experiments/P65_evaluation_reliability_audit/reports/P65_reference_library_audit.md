# 1,903 条参考结构与可恢复训练库

【已直接核查】 按原材料 ID、源行和 CIF SHA 回配，按同约分组成重新完成结构级并集去重。1,903 个监督结构和 21,680 个外部训练结构在此固定匹配口径下无合并重叠。P29/P62/P63/P60 条件阶段的 1,847 是 1,903 的子集，P27/P60 的外部组相同。21,680 行外部构成来自原 MP-20 官方训练快照的可用分组，无标签训练指未以形成能为训练目标。[P26_dataset_A_manifest.csv](../../P26_dataset_reconstruction/reports/P26_dataset_A_manifest.csv) · [B_external_train.csv](../../P27_pretrain_transfer/data_manifest/B_external_train.csv) · [train.json](../../P62_serialization_marginal_likelihood/equivalent_views/train.json) · [input_lock.json](../../P64_distribution_preserving_finetuning/manifests/input_lock.json)

| 档案键 | 原行 | 结构类 | 旧库覆盖结构类 | 覆盖 | 未判定 |
| --- | --- | --- | --- | --- | --- |
| supervised | 1903 | 1903 | 1903 | 100.00% | 0 |
| eligible_A | 1847 | 1847 | 1847 | 100.00% | 0 |
| P29 | 1847 | 1847 | 1847 | 100.00% | 0 |
| P27_external | 21680 | 21680 | 0 | 0.00% | 0 |
| P60_external | 21680 | 21680 | 0 | 0.00% | 0 |
| P60_conditioned | 1847 | 1847 | 1847 | 100.00% | 0 |
| P63 | 1847 | 1847 | 1847 | 100.00% | 0 |
| union | 23583 | 23583 | 1903 | 8.07% | 0 |

## 交集

| 档案对 | 身份交集 | 结构类交集 |
| --- | --- | --- |
| supervised:P27_external | 0 | 0 |
| supervised:eligible_A | 1847 | 1847 |
| supervised:P29 | 1847 | 1847 |
| supervised:P60_external | 0 | 0 |
| supervised:P63 | 1847 | 1847 |
| P27_external:eligible_A | 0 | 0 |
| P27_external:P29 | 0 | 0 |
| P27_external:P60_external | 21680 | 21680 |
| P27_external:P63 | 0 | 0 |
| eligible_A:P29 | 1847 | 1847 |
| eligible_A:P60_external | 0 | 0 |
| eligible_A:P63 | 1847 | 1847 |
| P29:P60_external | 0 | 0 |
| P29:P63 | 1847 | 1847 |
| P60_external:P63 | 0 | 0 |

[reference_manifest.csv](../reference_library/reference_manifest.csv) · [exposure_summary.json](../reference_library/exposure_summary.json)
