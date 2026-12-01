# P45 历史证据的适用范围

【已直接核查】C2 动态端点引用与闭合预算已有跨权重的生成证据。P30 的 300 请求下 C0/C2 合理唯一为 83/246；吞吐受 CPU 重构并行影响。同一 C2 继续用作强解码对照。P44 在较高 C2 基线下比较，D3 104/128、MLE 103/128、跨度 101/128，统一条件 NLL 较 MLE 高 0.2160 nat/token。以上仅用于研究动机，不和 P45 的继续训练合并统计。[P30 决策](../../P30_constrained_curriculum/reports/P30_decision.md) · [P44 决策](../../P44_grammar_aware_event_denoising/reports/P44_decision.md)。

| 历史 | 可保留的结论与限制 | P45 的区别 |
| --- | --- | --- |
| [P17 Cross-Attention](../../P17_cross_attention/reports/P17_decision.md) | 三权重的 500 步插层及残差配置 STOP。条件响应和结构闭合是不同问题。 | 用其中原架构 M1 共同起点。 |
| [P18 Graph Bias](../../P18_graph_attention_cpu/reports/P18_decision.md)、[P19 合法端点损失](../../P19_legal_endpoint_loss/reports/P19_decision.md) | 冻结探针没有支持新增偏置或合法端点辅助损失，有限任务。 | 真实下一词仍计 CE，未来词头与主干共训。 |
| [P22 RBF](../../P22_rbf_eos_curriculum/reports/P22_decision.md)、[P29 CFG](../../P29_serialization_cfg/reports/P29_decision.md)、[P28 FUDGE](../../P28_fudge_mbr/reports/P28_decision.md) | 各自条件控制口径/近远分层或生成未过。 | 直接用原条件标量，预测多个未来位置。 |
| [P32 MRT](../../P32_mrt_graph_dbs/reports/P32_decision.md)、[P34 GRPO](../../P34_mapelites_grpo/reports/P34_decision.md) | 单 Seed 或固定候选/短更新，结构、吞吐或护栏不足。 | 不用候选奖励、排序、重抽或池内选择。 |
| [P33 精确投机](../../P33_exact_speculative_decoding/reports/P33_decision.md) | 合法支持集及接受校验通过，可作工程提速，未构成另一论文核心。 | P45 生成只有 head 1，原算子缓存，辅助头完全离线。 |
| [P35 Pointer Head](../../P35_factorized_structured_head/reports/P35_decision.md) | 三冻结主干的端点参数化明显退化。 | 原 head 忠实复制，辅助分支预测原词表，完整主干联合更新。 |
| [P36 蒸馏](../../P36_constrained_decoding_distillation/reports/P36_decision.md)、[P37](../../P37_on_policy_distillation/reports/P37_decision.md) | 前缀非法质量改善未换来稳健端点。单训练种子不足以否定整个家族。 | 原真前缀和真未来标签，无教师。 |
| [P41 手工粗计划](../../P41_coarse_to_fine_generation/reports/P41_decision.md)、[P43 层次事件](../../P43_structured_sequence_research/reports/P43_decision.md) | 节点计数/边密度控制后缺增量。P43 全层次架构未训练，平坦近等价探针失败。 | EA1 事件只决定辅助标签归属。潜变量方案不用两项手工计划。 |
| [P44 D3](../../P44_grammar_aware_event_denoising/reports/P44_decision.md) | 结构遮蔽恢复改善，真实前缀 NLL 和 C2 共同门失败。 | 始终用自然因果前缀。训练与推理共享原 H1。 |

【由数据推断】可淘汰一组实际配置，不能给冻结探索以外的模型族作笼统判定。P45 使用共同初始化、完整预算下主干更新、实际参数匹配、固定 300 请求、按晶体组重新去重的配对区间。独立训练仍只一个 Seed。
