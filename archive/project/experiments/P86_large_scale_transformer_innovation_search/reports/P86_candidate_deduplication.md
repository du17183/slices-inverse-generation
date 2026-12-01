# P86 机制、先行试验与去重

核查日期 2026-11-28。P86 样本与 P85 的独立历史集分开，历史结果只作决策背景。预训练移植适配在当前数据上验证，论文原规模和作者训练语料不移入 P86。

| 候选 | 本地先行实验和裁决 | 本轮受测机制和差异 |
| --- | --- | --- |
| Depth-Attention | [P85 ResFormer](../../P85_transformer_architecture_benchmark/reports/P85_final_decision.md) | 旧为沿深度复用初始 V，固定每层混合参数。本轮查询依赖的同位置跨层 K/V 路由。 |
| M3Former | [P85 DenseFormer](../../P85_transformer_architecture_benchmark/reports/P85_final_decision.md) | DWA 是单一静态层混合。本轮从 Q/K/V/残差分角色、分通道组读取。 |
| DeepCrossAttention | [P85 DenseFormer 与 ResFormer](../../P85_transformer_architecture_benchmark/reports/P85_final_decision.md) | GRN 通道先验叠加当前 Token 门控，Q、K、V 独立读取，深度权重与 M3Former 的分组 softmax 不同。 |
| Attention Residuals | [P85 DenseFormer](../../P85_transformer_architecture_benchmark/reports/P85_final_decision.md) | 根据残差增量内容做深度 softmax。旧 DWA 的全局 learned weight 切换为每 Token 深度注意力。 |
| SATFormer | [P85 ResFormer/Gated Attention](../../P85_transformer_architecture_benchmark/reports/P85_final_decision.md) | 逐 KV 头选择自早层读取。P85 Gated 在注意力输出处门控，ResFormer 复用固定混合。 |
| mHC | [P85 DenseFormer](../../P85_transformer_architecture_benchmark/reports/P85_final_decision.md) | 双流、非负双随机残差传递与深度动态读取为一组扩展。作者大规模内核另列。 |
| Hyper-Connections | [P85 DenseFormer](../../P85_transformer_architecture_benchmark/reports/P85_final_decision.md) | mHC 的非流形祖先及多流基准，实验共享多流家族排名。 |
| HiRes | [P85 DenseFormer](../../P85_transformer_architecture_benchmark/reports/P85_final_decision.md) | 四层组边界读写宽残差，组内更新正常执行，控制宽状态的频率。 |
| VWN | [P85 DenseFormer](../../P85_transformer_architecture_benchmark/reports/P85_final_decision.md) | 多流扩展 embedding 及可学习虚拟宽度读写，移植静态 GHC 的单一机制，作者组合的 MTP 单独审计。 |
| Differential Transformer | [P85 Gated Attention](../../P85_transformer_architecture_benchmark/reports/P85_final_decision.md) | 两分支 attention map 相减，去公共成分。旧 Gated 只有一个 attention map。 |
| AdaMTP | [P46–P55 的 MTP 试验](../../P55_constraint_triggered_mtp/) · [P83 等预算](../../P83_k2_equal_budget_independent_validation/) | 从冻结模型在当前语料的局部熵曲线确定监督深度，带辅助预热；原论文额外自蒸馏数据和训练策略不在本合同。 |
| 正向与逆向课程 MTP | [P83 等预算](../../P83_k2_equal_budget_independent_validation/) | 比较等主 Token 的 K=1→2→3 与逆序，记录辅助标签总数。两臂属同机制。 |
| FSP | [P50 未来监督](../../P50_mtp_future_supervision_research/) | 存量 MTP/TOP 的监督是分位置或局部事件。本轮预测完整剩余合法训练序列的词袋存在性，无顺序标签，训练外关闭。 |
| MuToR | [P50 真实生成](../../P50_mtp_future_supervision_research/MuToR/reports/P50_MuToR_pilot.md) · [P51 等时复核](../../P51_mtp_forensic_audit/reports/P51_MuToR_R5_clock_reaudit.md) | 本地已使用前缀寄存器读取未来标签及保留原 H1 推理。原实验在等时和生成护栏下 STOP。本轮不重训，也不算已完成 P86 新臂。 |
| MBF | [P85 Canon-B](../../P85_transformer_architecture_benchmark/reports/P85_final_decision.md) | Canon 在固定局部因果算子上做共享序列混合。本轮在 attention 输出后并行因果窗口 3/5/7，按注意力头门控。出版社摘要可核实，作者完整默认实现未取得。 |
| Mega EMA | [P57-B GA-SRM](../../P57_grammar_addressed_ssm_memory/P57B/reports/P57B_decision.md) · [P85 Canon](../../P85_transformer_architecture_benchmark/reports/P85_final_decision.md) | 截长 16 的衰减状态算子、不访问历史图地址，单机制消融；无原论文全架构重构。 |
| Dynamic Tanh | [P85](../../P85_transformer_architecture_benchmark/reports/P85_final_decision.md) | 保持原 LN 初始化并连续引入有可学尺度的点运算，在相同训练预算估计结构取舍。 |
| xIELU | [P85](../../P85_transformer_architecture_benchmark/reports/P85_final_decision.md) | 可学习的积分 ELU 对称支路替代原 MLP 激活，身份混合迁移。 |
| Squared ReLU | [P85](../../P85_transformer_architecture_benchmark/reports/P85_final_decision.md) | 净替换速度代理对照，保留 Primer 的平方激活子机制。 |
| Engram | [P57-B GA-SRM](../../P57_grammar_addressed_ssm_memory/P57B/reports/P57B_decision.md) | 双表素数分桶、短 n-gram 与当前隐状态读取，和由 SLICES 文法地址维护的动态 SSM 状态不同。 |

[P55 的完整序列因果统计与 K2 成熟对照证据](../../P55_constraint_triggered_mtp/)用于区分成熟辅助监督与生成贡献。B15 的按位置动态未来跨度为后继设想，依赖第一轮过门。本轮 P85 已停止的四个同配置臂均不重启。P86 的各类移植属于针对已有机制的实验比较，成果能否成为计算机算法创新依赖后续机制隔离和独立复验。

[迁移实现](../src/architecture86.py) · [算子实现](../src/modules86.py) · [文献目录](P86_literature_catalog.md)。

## 既有实验的复用边界

- P83 的标准 K2 是成熟辅助训练基线。等 CUDA 更新时钟时 K2−MLE 为 +0.33 pp，训练 Seed 级 95% CI 为 [−28.46, +29.13]，冻结裁决为 STOP。P86 的单 Seed 等时结果不改变该裁决。[P83](../../P83_k2_equal_budget_independent_validation/reports/P83_final_decision.md)
- 语法动态合法集合损失和对约束触发位置单独加权已有阴性证据，P86 的课程、条件熵和 FSP 均保留原主损失，未重启这些规则。[P19](../../P19_legal_endpoint_loss/reports/P19_decision.md) · [P47](../../P47_constraint_aware_mtp/reports/P47_decision.md) · [P55](../../P55_constraint_triggered_mtp/reports/P55_decision.md)
- 历史顺序式 MTP、增量周期关系目标没有通过当轮放行门。本轮多未来头均不在正式解码增加预测调用。未来若用边事件训练，至少需要与这些历史机制重新界定干预。[P49](../../P49_sequential_mtp/reports/P49_decision.md) · [P54](../../P54_incremental_periodic_relation/reports/P54_decision.md)
- 层级序列化、EML、Flow、离散扩散和条件 VAE 对应其他机制，P86 使用冻结 SLICES 序列顺序的自回归模型，沿用标准重构，不将其他任务的历史效应并入。[P59](../../P59_flowllm_crystalflow_adaptation/reports/P59_decision.md) · [P60](../../P60_structure_aware_discrete_diffusion/reports/P60_decision.md) · [P62](../../P62_serialization_marginal_likelihood/reports/P62A_decision.md) · [P63](../../P63_eml_multiseed_mechanism_attribution/reports/P63_replication_decision.md) · [P68](../../P68_conditional_transformer_vae/reports/P68_final_decision.md)
- BSP、保留预训练能力与 LoRA 另有原合同。这里使用原 D20000 真实形成能条件，统一主 Transformer 微调，对照同 P82 生成路径。训练范围与历史结果分别计入。[P76](../../P76_bidirectional_structure_property_mattergpt/reports/P76_A_admission_decision.md) · [P78](../../P78_independent_early_stopping_validation/reports/P78_final_decision.md) · [P80](../../P80_lora_k2_low_resource_replication/reports/P80_final_decision.md) · [P81](../../P81_supervised_data_scaling/reports/P81_final_decision.md) · [P82](../../P82_large_scale_conditional_control_replication/reports/P82_final_decision.md)
