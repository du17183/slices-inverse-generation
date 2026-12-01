# P105-I · 独立算法审计

| 候选 | 数学对象 | 真实数据/计算 | 与已有研究和 P63 的差别 | 裁决 |
|---|---|---|---|---|
| FVML | 有限去重序列和，可精确可微 | 两视图可精确复算，学习权重集中在原序，全部训练已知视图 +9.44% Token | 与 P63 的 τ=1 A5 具有同一目标。GRAN 对有限排序族边际化，分子工作累计有限 SMILES 质量 | STOP，作为诊断保留 |
| Importance-Weighted ECML | 在计算得出的全 q 下，估计真实 E2 的 Z | 单节点固定域有已知 q，但真实 SLICES 未完成支撑，真实两视图 IS 只近似已可精确的两个数，合成大域方差高 | 现有重要性与 latent order 机制覆盖；周期电压轨道计数仍可形成领域技术 | BLOCKED，不训练 |
| Variational ECML | q 的 ELBO，理想是完整周期域 | 固定 q 等梯度，完整可计算 q 不具备。可学习提议没有离线收益证据 | OM/JMLR 已学习节点排列 posterior。改 q 到周期图尚缺可证创新 | BLOCKED，不训练 |
| REVA | 平均视图 log-likelihood | P104 降敏感性，生成均差 −0.33 pp | 既有随机表示和 SLICES 增强，延续 P104 STOP | 历史基线 |

周期电压图的整数基与代表元使真实支持认证比普通图标号更复杂，这个差异是一个研究问题。要称独立机制，需要同时定义可计算且完整的周期轨道密度，证明或测到稳定的预算内估计，给出超出普通固定顺序/有限和对照的生成价值。现有数学式和狭域合成例不足以满足。P104 代价与 P63 的冻结结论均未改动。

[文献核查](P105_ecml_related_work.md) · [P63 阶段裁决](../../P63_eml_multiseed_mechanism_attribution/reports/P63_final_decision.md)

源码核对补充。P63 A5 调用 P62 两视图损失，τ=1 时每组返回 −logsumexp(−NLL₁,−NLL₂)+log 2。随后以批内有效 Token 总量作固定归一化。对两个不同合法且等长的视图，log 2 为参数无关常数，批归一化只加共同尺度，因而与 P105 的两视图有限求和具有相同的组内权重和对应训练梯度。这个细节使两者的目标数值可有常数差，核心训练机制相同。

[P63 调用](../../P63_eml_multiseed_mechanism_attribution/src/loss63.py#L9) · [P62 实际 loss](../../P62_serialization_marginal_likelihood/src/loss62.py#L23)
