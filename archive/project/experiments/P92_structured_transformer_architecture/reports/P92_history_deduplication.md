# 历史代码与新原型的可证伪差异

| 历史证据 | 已达到的阶段 | P92 边界 |
| --- | --- | --- |
| [P18](../../P18_graph_attention_cpu/reports/P18_decision.md) | 冻结 CPU 图偏置门 STOP | 节点关联改注意力打分。PRA 在输出端学习概率混合；PSCT 只调融合后通道。 |
| [P35](../../P35_factorized_structured_head/src/heads35.py) · [裁决](../../P35_factorized_structured_head/reports/P35_decision.md) | 3 个冻结主干及 200 更新 CPU Head，未做自由生成。U/V −28.38/−15.66 pp，STOP | PRA 以全词表单位概率混合，保留普通 LM 路径并联合微调整模，允许端点与 EOS/新节点竞争。P35 在硬合法集合内替换条件分布并保持旧组概率质量。FEPT 单独学习组概率和组内似然，不读 C2 合法集合。 |
| [P41](../../P41_coarse_to_fine_generation/reports/P41_decision.md) · [P43](../../P43_structured_sequence_research/reports/P43_decision.md) | 粗计划/事件 CPU 统计。P41 STOP，P43 A2 仅设计，B 去噪放行 P44 | HET 固定已提交事件的一层因果全局流与预训练逐 Token 联合训练，事件流既不预测未来计划也不读未来图。P43 A2 是最近的先行设计，原创性仅限具体机制与对照。 |
| [P57-B](../../P57_grammar_addressed_ssm_memory/P57B/reports/P57B_decision.md) · [寻址代码](../../P57_grammar_addressed_ssm_memory/src/memory.py) | GP​U 实跑，STOP | 外部按给定地址取节点状态及 SSM。PRA 对所有可见节点学习引用分布。HET 在事件序号因果自注意，PSCT 不设额外记忆和查询。 |
| [P73](../../P73_c2_failure_mechanism_audit/reports/P73_final_decision.md) · [P74](../../P74_disconnected_graph_reconstruction_audit/reports/P74_final_decision.md) · [P75](../../P75_component_aware_reconstruction/reports/P75_final_decision.md) | CPU 根因与后端合同。C2 终止补丁工程通过 | P92 沿用原评估回环。图合法与可重构是不同指标，三维分量自由度不会因模型分数单独变化而消失。 |
| [P85](../../P85_transformer_architecture_benchmark/reports/P85_final_decision.md) · [P86](../../P86_large_scale_transformer_innovation_search/reports/P86_final_decision.md) | 已实际训练。Canon/P85 STOP，P86 曾多选复验 | Canon 改 Token 卷积，DepthAttention 沿网络深度读层。新 HET 聚合完成事件语义并沿时间面读出。 |
| [P87](../../P87_positive_transformer_candidate_replication/reports/P87_final_decision.md) · [P88](../../P88_adamtp_structure_aware_mechanism/reports/P88_final_decision.md) | 三 Seed / 单 Seed 实跑。Ada 尚条件性，FixedCoverage 放行复验，StructureAware STOP | P88 使用前缀分数在离线辅助标签中选择位置，不改变主模型概率参数化。FEPT/HET/PSCT 可见输入只来自同一前缀。 |
| [P90](../../P90_beyond_mtp_transformer_component_search/reports/P90_final_decision.md) · [P91](../../P91_moe_attention_architecture_research/reports/P91_final_decision.md) | 单 Seed 实跑，均 PILOT STOP | CoPE/FIRE 调全 Token 位置坐标。P92 词序和旧位置递推未变。P91 的 MoE、QK-Norm、Talking Heads 均不重跑。 |

另核对 P45–P55 的 MTP、损失和关系预测，P63 三 Seed EML 的多表示似然，P68 的条件潜变量，P70–P72 的多样性和周期图覆盖诊断，P82/P83 的规模和 K2。它们分别改变未来监督、表示边际、潜变量、结果分组、数据与训练预算。P92 不重用这些失败配置作为新方法。

[P14–P91 重点原裁决文件与 SHA](../manifests/p14_p91_decision_index.json)保留命名相近而实验层次不同的项。P35/P41 的 CPU 探针与 P57-B 实跑 STOP 分开。P43 A2 提出类似结构组织，但没有相同全模型训练、全长 KV 和自由生成。HET 的形式有先例，独立贡献需用 P92 实验检验，而非依赖命名或应用场景。
