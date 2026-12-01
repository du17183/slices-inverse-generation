# 历史机制对照

- P27 预训练再条件迁移，包括冻结或部分解冻，同监督量 NLL 改善而正式生成门未过。这是学习参数和转移初始化的对照。与本轮的已训练模型离线融合分别报告。[P27](../../P27_pretrain_transfer/reports/P27_decision.md)
- P30 原生约束解码控制端点可寻址与闭合预算。C2 相对 C0 有较高合理唯一产出，同时有几何集中风险。两种解码均继续从各自分母报告。[P30](../../P30_constrained_curriculum/reports/P30_decision.md)
- P36/P37 用 C2 轨迹或同前缀教师信号训练，属于知识蒸馏和在线监督改变。P37 非法质量改善未转化为可靠的 C0 合理唯一增量。P64 使用无训练的插值，KL 仅衡量已存权重的分布位移。[P36](../../P36_constrained_decoding_distillation/reports/P36_decision.md) · [P37](../../P37_on_policy_distillation/reports/P37_decision.md)
- P46 K2 用两步 token 监督，C2 合理唯一改善，同时对冻结起点的库外产出有差距。P48 固定辅助权重 W3 仍改变训练梯度。P64 比较的是 P63 已训练的标准 K2。[P46](../../P46_mtp_k2_replication/reports/P46_decision.md) · [P48](../../P48_mtp_auxiliary_task_optimization/reports/P48_decision.md)
- P62 TLS 改序列化，标准 EML 改有限视图损失。P63 的复验与梯度归因保留 EML STOP，A0 为共同 P17 M1，C2 库外合理唯一 88.07%，K2 84.80%，EML 76.20%，多视图 MLE 73.73%，原序 MLE 69.73%。迁移差异可能来自重复、数据覆盖、条件和概率，不把这些观察解释为必然遗忘。[P62](../../P62_serialization_marginal_likelihood/reports/P62_final_decision.md) · [P63](../../P63_eml_multiseed_mechanism_attribution/reports/P63_key_result_tables.md)

本轮只有三份 P63 微调来源。独立 Sampling RNG 估计这些模型在固定任务上的效应。生成的弱代理和历史材料数据覆盖限制保持。
