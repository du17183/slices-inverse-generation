# K2 Parallel MTP 源码与结果

【直接核查】共享主干产生因果 h_t。原词表投影 W h_t 预测 x_{t+1}，附加因果 block 的 W B(h_{≤t})_t 预测 x_{t+2}。两者共享 183 词投影。有效标签两项 CE 分别平均，再按照 0.5/0.5 加权。用 −100 排除 padding 与缺失未来标签。真实 x_{t+1} 未作为辅助路输入。推理只使用主头。此为标准并行 MTP 的任务适配，新增一层，不继承文献的等训练计算或投机加速结果。[主辅前向及损失](../../P45_advanced_sequence_architecture/src/mtp45.py#L63) · [标签](../../P45_advanced_sequence_architecture/src/data45.py#L61) · [K2 初始化](../../P46_mtp_k2_replication/src/arch46.py#L9)。

P93 未来 Token 置换时，早位主头和辅助头 logits 在预设容差内一致；关闭 PRA 与 K2 原路一致。P112 在真实视图上重新推导 72,801 个 t+2 标签，均通过。合法的多步损失与独立周期图预测增益是两个结论，后者缺公平预算证据。[P93 因果测试](../../P93_pra_k2_synergy_validation/src/contracts.py) · [P112 标签门](../manifests/REVA_schedule_CPU_gate.json)。

| 阶段 | 端点口径 | 核查结果 |
|---|---|---|
| P89 | 三训练 Seed 8901/02/03，各臂每 Seed 500，C2＋ALIGNN 形成能联合产出 | K2 57.00、59.20、53.00%，均值 56.40±3.14%。MLE 46.80±7.35%，差 +9.60 pp，FixedCoverage 46.20%，差 +10.20 pp。P89 的主检验是 FixedCoverage 对类型匹配随机。 |
| P91 | Seed 9101，1500 更新，各 300 个 C2 请求，区间按请求 | ALIGNN 联合 46.67→56.67%，+10.00 pp [5.55,13.88]，P0 联合 24.00→23.33%。 |
| P92 | Seed 9201，2000 更新，300 请求，C2 | ALIGNN 联合 MLE/K2/PRA 为 53.67/60.67/52.33%，合理唯一 90.00/91.00/96.00%。 |
| P93 | 三训练 Seed，每臂每 Seed 500，目标 −1.0，形成能窗口 ±.35 | K2 57.00% vs MLE 53.20%。训练主 Token、辅助 Token、更新时钟在原始配置中逐臂核对。 |
| P83 | 三训练 Seed，等更新、等主 Token、等训练更新时钟分别算 | 等主 Token +5.44 pp，等时钟 +0.33 pp，Seed 95% [−28.46,+29.13]，等时仅一 Seed 正向。 |

等更新及等主 Token 仍给 K2 增加辅助监督和 block 计算。以上区间和属性指标依各写定协议，尤其单 Seed 请求区间不能复作三 Seed 证据。保留 K2 作训练基线，独立性及公平成本证据不足以确立为第二创新点。

[P89](../../P89_fixedcoverage_multiseed_validation/reports/P89_final_decision.md) · [P91](../../P91_moe_attention_architecture_research/reports/P91_generation_results.md) · [P92](../../P92_structured_transformer_architecture/reports/P92_final_decision.md) · [P93 训练复算输入](../data/P93_source_arm_results.csv) · [P83](../../P83_k2_equal_budget_independent_validation/reports/P83_final_decision.md)。

P89/P91/P92 的 20 条候选权重配置逐一重新计算 SHA256，全部一致。[原始配置指标](../data/P89_P91_P92_raw_metrics.csv) · [Checkpoint 复核](../data/P89_P91_P92_checkpoint_rehash.csv)。
