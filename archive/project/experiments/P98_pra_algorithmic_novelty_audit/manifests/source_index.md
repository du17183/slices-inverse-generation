# P98 来源索引

## 仓库身份

| 位置 | 本次只读 rev-parse HEAD | 说明 |
|---|---|---|
| [实验根目录](../../../) | 无独立 Git HEAD | P93 的 git_identity.json 也记录该目录无独立 Git 仓库 |
| [SLICES-v4.0.2](../../../repositories/SLICES-v4.0.2) | `94ef8e079b69c37138159805e3c701b8df87a5d7` | 与 P93 冻结身份一致 |
| [MatterGPT 本地副本](../../../repositories/MatterGPT) | `be8eadeb0aad99aab587d87bdc53402f5ad7b68e` | 不将 HEAD 当作全部 P93 自研模块的版本 |
| [SLICES-PLUS 本地副本](../../../repositories/SLICES-PLUS) | `d4dfb743dc413e0d292b04e2ce1e8af4c314b470` | 只记录 HEAD，实验运行代码用自己的清单 |

## 代码定位与身份

- [P92 角色和因果状态](../../P92_structured_transformer_architecture/src/models92.py:22) 负责输入角色和按位置的声明计数。
- [P92 Pointer](../../P92_structured_transformer_architecture/src/models92.py:159) 负责 Q/K、Gate、混合及增量写入。
- [P92 双流前向](../../P92_structured_transformer_architecture/src/models92.py:251) 以及 [P93 Combined](../../P93_pra_k2_synergy_validation/src/combination.py:11) 是主训练、辅助头与推理头的连接点。
- [P45 MTP loss](../../P45_advanced_sequence_architecture/src/mtp45.py:89) 等权组合主、辅助 CE。 [历史 C2 状态](../../../p15_20261122/src/constraints.py:116) · [P30 采样及对数概率掩码](../../P30_constrained_curriculum/src/sample30.py:29) · [P86 批计时](../../P86_large_scale_transformer_innovation_search/src/generate86.py:29)。
- [P93 冻结训练协议](../../P93_pra_k2_synergy_validation/reports/P93_protocol.md) · [P93 依赖汇总](../../P93_pra_k2_synergy_validation/manifests/upstream_sha.json) · [P93 归档指针字段](../../P93_pra_k2_synergy_validation/src/diagnostics93.py:103)。
- [P95 阶段漏斗](../../P95_reconstruction_property_bottleneck_attribution/reports/P95_recomputed_funnel.csv) · [P96 数组归并](../../P96_component_aware_backend_repair/src/run_panel96.py:144) · [P97 按格计时与结构指标](../../P97_multitarget_pra_k2_validation/reports/P97_structure_results.csv)。
- [输入字节与父级封存 SHA](input_sha256.csv) · [额外上游依赖 SHA](upstream_code_sha256.csv) · [文献 DOI/arXiv、作者代码与原文定位](../reports/P98_reference_method_comparison.csv)。
