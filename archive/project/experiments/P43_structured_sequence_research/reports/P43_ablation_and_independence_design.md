# P43 消融与独立性

## 核心对照

A 同一合法集、同前缀观测范围与同一目标数据，在 A0 平坦、A1 类型因式、A2 事件尺度全局加局部、A3 冻结路由、A4 参数匹配的平坦模型之间比较。A3 再比同分组 logit 倾斜。A2 再比较固定长度分段和关闭事件全局记忆。先报 Token NLL、类型 NLL、整边 exact、EOS、长序列。当前 A 在进入完整模型之前停止。

B 以同一个原双流因果 MatterGPT 做 D0–D5，训练格式和数据均可独立于 A2。D1–D5 每个样本上正常参与损失的标签数量固定为 K_i，输入槽数一致。普通 next-token 的 D0-K 在真前缀里按每结构预抽 K_i 个标签参与 loss，其他目标置 −100，保证有效标签总曝光、读取词元数、更新和晶体组/批调度都一致。D0-full 的每个有效位置均计算 MLE，同时间作为强实用基线；其监督计量单列。通过运行时钟与计算 Token 核验是否真正等预算，再报告各路线的有效标签计数。全 MLE 的所有目标均有效，因此无法在同一结构和一次迭代里同时得到 100% MLE 标签和 15% 去噪标签。分设 D0-K 和 D0-full 才能回答等目标曝光与等时钟两个问题。条件监督迁移所有臂逐批完全相同，另与纯 A 监督且占用同总时钟的 P27 式对照核对。Pilot 不混入不同祖先权重的公开模型。

A2 研究**推理时**如何编码和调度全局事件。D3 研究**训练时**如何构造输入与目标，部署仍然逐 Token。D3 可独立应用于原 MatterGPT；A2 可只用 MLE，无去噪预训练。两者共用真事件解析、原词表与评价，因式、训练目标和推理成本不同。独立性是工程定义；目前只有 B 有正向探针证据。若未来两者独立通过，再以原模型、单 A2、单 D3、A2+D3 做训练×架构的二因素对照。当前不开组合实验。

## 历史去重

| 历史 | 已有结果及与 P43 的区别 |
| --- | --- |
| [P14 v4.0.2](../../baseline_eform_seed42/config.yaml)、[P16](../../P16_constraint_validation/reports/P16_decision.md)、[P30](../../P30_constrained_curriculum/reports/P30_decision.md) | 使用原权重身份、前缀约束和相同重构协议。P16 的 C2 统一门因吞吐未放行；P30 并行后 C2 合理唯一/分钟优于 C0，仍并列 C0/C2。C3 开销差不可算 P43 自带收益。 |
| [P17 条件交叉注意力](../../P17_cross_attention/reports/P17_decision.md) | 联合条件门未过。P43 不更换性质输入或添加条件 Cross-Attention；D3 复用原投影。 |
| [P18 图 Attention](../../P18_graph_attention_cpu/reports/P18_decision.md) | 复用真前缀语法和角色；不替换 attention bias。未来 A2 图读出有重叠，需同结构记忆消融。 |
| [P19 合法端点 loss](../../P19_legal_endpoint_loss/reports/P19_decision.md) | STOP，合法 CE 与排序未达门。P43 预测完整三元组，训练损失仍为原词元 CE。 |
| [P20 多视图对比](../../P20_multiview_contrastive_cpu/reports/P20_decision.md) | 可构造等价视图，但整模型未放行。D3 从单个固定原串构造，不增加等价视图或对比头。 |
| [P24 ICL](../../P24_nlp_training_algorithms/reports/P24_decision.md) | 等曝光后增益反转，生成门失败。P43 逐组固定读入量和标签预算，不做长度课程。 |
| [P27 预训练](../../P27_pretrain_transfer/reports/P27_decision.md) | MLE 无标签 + 迁移。等算力 C2 合理唯一未获改善。P43 D3 只改可见内容和恢复目标，同数据 MLE 仍是基线。 |
| [P29 加强序列化/CFG](../../P29_serialization_cfg/reports/P29_decision.md) | 替代泛化有信号，生成未放行，CFG STOP。P43 不改变原始合法次序，也不添加 CFG。 |
| [P34 MAP-Elites / GRPO](../../P34_mapelites_grpo/reports/P34_decision.md) | 均 STOP。P43 没有候选搜索或奖励选择。 |
| [P35 Pointer](../../P35_factorized_structured_head/reports/P35_decision.md) | 低维指针头 U/V 降约 28.38/15.66 pp。重新参数化端点和更换整个建模时钟分开。A2 仍需普通原 head 作对照。 |
| [P36 离线 KD](../../P36_constrained_decoding_distillation/reports/P36_decision.md)、[P37 在线 GKD](../../P37_on_policy_distillation/reports/P37_decision.md) | 合理唯一门未过。D3 无教员、无样本 rollouts，仅已有无标签结构。 |
| [P39 EOS 分叉](../../P39_eos_boundary_branching/reports/P39_decision.md) | 总体几何门失败。P43 训练目标保留真实 EOS，自由生成共享旧预算和终止，禁止额外分支。 |
| [P40 条件诊断](../../P40_condition_hierarchical_generation/reports/P40_decision.md)、[P41 粗计划](../../P41_coarse_to_fine_generation/reports/P41_decision.md) | P40 描述条件有效及规模先验，P41 控制组成与长度后没有独立闭合增量。P43 不把节点数和边密度设成外部计划目标。 |
| [P42 同组成残差](../../P42_composition_residual_identifiability/reports/P42_decision.md) | 缺同口径同组成结构对。最新 P43 任务暂停旧数据扩展；保留原 P42 结果，仅做计算机序列机制。 |

## 选择性和误差

B 的主区间固定 D2 和五种共同测试混合。A_val、每种 mask、D5 对 D3、长序列都是支持或消融指标。样本 CI 是组重抽而非训练 Seed CI；采用固定持出和全部尝试留档。只有独立确认预先指定的生成端点并保持多样性才能主张算法增益。
