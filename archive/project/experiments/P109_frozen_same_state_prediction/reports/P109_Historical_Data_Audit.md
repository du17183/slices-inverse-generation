# P109 历史数据复用审计

【已直接核查】P108 校验通过。P104 提供 5,201 个认证严格同状态组（10,427 个成员）；相同结构 ID 内的边序不同、节点身份和有向带平移边事件集合相同。P104/P105 留的是全序列似然标量，严格对照所需的 183 词完整向量归档为 0。

P38 核对了 27 个 C2 NPZ 和归档 SHA，包含 300 个请求与 62,529 个有限 FP logits。P38 与 P104 仅有 1 个前缀哈希+位置键相交；P38 有 **0** 个请求与本轮 checkpoint SHA 对齐，此条件已经排除全部严格复用。仍保留原记录的模型键、任务、请求数，不用跨 checkpoint 拼 A/B，不以近似的周期图或材料组成补齐。严格历史可复用预测配对为 **0**。

| P104 划分 | 完整合同可用于配对的组 | 可用于抽取的结构 | 本轮实测结构 |
|---|---:|---:|---:|
| train | 4,661 | 1,843 | 128 |
| val | 259 | 238 | 128 |
| test | 276 | 237 | 237 |

- 5,201 组中有 3 组在该位置缺原序视图，1 组合法支持为单候选，1 组没有合格的等位置/角色负对照；按封存协议留原因。其余 5,196 组可用于本设计中的抽取。
- P104 同结构配对同时核查了原始 CIF SHA、图状态键、预测位置、实际 token 前缀、原子 ID、属性条件及同支持。训练和验证 Pilot 与 test 的原始 CIF SHA 零交叠。这里沿用 P104 结构划分，未宣称独立模型训练 Seed 或外部材料库验证。
- checkpoint、词表、C2、计划 SHA 与已入选 Token 见 [配对锁](../manifests/pair_lock.json)。P38 文件和九个历史权重/任务条目见 [历史清单](../manifests/historical.json)。[逐组排除](../manifests/group_exclusions.csv) · [P104 原认证](../../P104_equivalence_aware_transformer_pilot/manifests/P104_equivalence_admission.csv) · [P38 旧重放](../../P38_token_level_diversity_attribution/data/replay_receipt.json) · [P108 历史证据](../../P108_b2_grouped_prefix_drift/reports/P108_prefix_group_data_audit.md)。
