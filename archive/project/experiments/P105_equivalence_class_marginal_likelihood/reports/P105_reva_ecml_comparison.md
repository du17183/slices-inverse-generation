# P105-F · 目标敏感性与自由生成

本轮没有新 FVML 或 Variational ECML 权重。按同一个 P104 MLE/REVA 权重、条件与 EOS 面板，计算一般序列平均 NLL、有限边际 NLL、有限固定均匀 q 的 ELBO 和最大/有效梯度权重。它们是对历史模型的不同评价函数。这个对照能够证明目标值不同，无法估计改变损失后会训练出什么模型。

P104 已冻结的三 Seed 自由生成合理唯一率 REVA−MLE 为 −1.33、−0.67、+1.00 pp，平均 −0.33 pp，95% Seed CI [−3.32,+2.65]；共同库外均差 +0.22 pp。固定两视图 log-prob 差则三个 Seed 均负，重排 NLL 三个都改善。一个结构的已知表示之间更均匀并不保证已知表示总质量上升。真实有限质量与生成质量的因果链仍无法识别：只有三个配对训练种子，且生成目标固定为 −1.00 并采用 C2 与属性/几何验收，而历史测试似然使用结构原有条件和无约束模型。

有限边际的梯度可以避免在已知两视图集合中专门优化均值 NLL 的目标错位。风险是几乎只强化原序。P63 的历史 FVML 训练已经细测，等有效 Token/更新和排序对照下，对冻结基座为 −11.87 pp，对 Hard-Min 为 −0.27 pp，对 Fixed-Best 为 +0.27 pp，后两者区间均跨零。不能混合 P63 和 P104 构造新增效应。

固定 q 的 ELBO 可完全计算且只相差常数地复用 REVA，真正学习可用全支持提议需要额外结构信息。几何、代理质量和 SLICES 表达空间是不同层面，本报告只对已观测层面给结论。

[目标推导](P105_reva_vs_ecml_mathematics.md) · [集中度与有限质量](P105_finite_mass_results.csv) · [P104 实际生成](../../P104_equivalence_aware_transformer_pilot/reports/P104_three_seed_statistics.md) · [P63 实际训练](../../P63_eml_multiseed_mechanism_attribution/reports/P63_final_decision.md)

同一 714 个模型条件的组（每模型族 238×3）上，平均完整视图 NLL 为 MLE 292.898、REVA 193.486 nats；有限边际 NLL 为 117.353、118.301；固定均匀两视图 ELBO 为 −292.204、−192.792，Jensen 的 KL 缺口从 174.851 降为 74.492 nats。有限下界变松/变紧与有限目标值改善是两个问题，本例界更紧且真实有限 log mass 更低。平均 entropy N_eff 1.00231、1.00212；梯度 Hill-2 为 1.00187、1.00157。

[目标值对照明细](P105_objective_by_model.csv)
