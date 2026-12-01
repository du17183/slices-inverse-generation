# 形成能与带隙的数据字典

| 字段 | 物理量与报告单位 | 固定 2379 行 | 溯源边界 |
|---|---|---|---|
| `formation_energy_per_atom` | 每原子形成能，eV/atom | 有限值 2379，零值 3，正值 78，范围 −4.30361 到 +0.07531，均值 −1.22985 | 源 CIF JSON 有列值，无元素参考态表、修正方案或 job ID。形成能有别于相稳定性所需的凸包距离 |
| `band_gap` | 电子带隙，eV | 有限值 2379，零值 1506，范围 0 到 16.5964，均值 0.78728 | 未核查是直接带隙、精确泛函或跨行一致的计算条件；16.5964 为极端值，保留 |

【已直接核查】上述数值、字段、缺失 0 和负带隙 0 由固定档案计算。Test 内 150/238 带隙为零。两属性 Pearson −0.604、Spearman −0.613，存在明显负相关。它们的标签相关包含化学空间组成因素。不同物理量始终除以各自容差后才合并。对 `(-2,1)`、`(-1,1)` 两个目标，238 个 Test 成员中仅 1 和 2 个满足双窗。 [分折统计](dataset_measurements.json) · [目标覆盖](../candidate_search/ranking_results.csv)

【已直接核查】MatterGPT 2024 文献的 Alex-20 方法节介绍了源于 Alexandria 的 280,033 条按条件筛过的结构；该文对生成件的 DFT 验证节用自旋极化 VASP、PAW/PBE、MPRelaxSet；不能凭该节补写本地 2379 行的计算签名。后来官方 Zenodo 数据版也有单独的发布信息。当前小队列带隙含大量零，构建脚本指向 `raw_mp20_dataset.csv` 的第 2、3 性质列，文件名与论文叙述不足以逐行鉴定库来源。Alexandria 官方同时有 PBE、PBEsol 与 SCAN 等数据。 [论文原文第 12、15 页](https://arxiv.org/pdf/2408.07608) · [官方归档](https://zenodo.org/records/16879675) · [Alexandria](https://alexandria.icams.rub.de/) · [锁定版本构建脚本](https://github.com/xiaohang007/SLICES/blob/94ef8e079b69c37138159805e3c701b8df87a5d7/MatterGPT/0_dataset/1_build_dataset.sh)

【未核查】没有证据认证本地每行的源数据库、DFT 泛函或参考态修正、全体一致的计算协议。此轮把两列视为固定发布参考标签。生成件的 NequIP+参考能形成能和 ALIGNN 带隙仅保存在另外的代理表，未拼入训练/验证/测试标签。CHGNet、M3GNet 或其它势没有在 P9 中计算新标签。 [生成档案](../reconstruction/Reconstruction_Audit.md)
