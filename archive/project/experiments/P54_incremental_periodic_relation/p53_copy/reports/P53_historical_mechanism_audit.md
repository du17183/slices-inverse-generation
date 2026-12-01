# 历史机制去重

|阶段|已做的机制或判定|P53 的区别与重叠|
|---|---|---|
|[P18](../../P18_graph_attention_cpu/reports/P18_decision.md)|增量图读出与 attention bias。原生/C2 因果通过，概率质量未过门。|复用同一 PrefixGraph。图连通、距离、节点引用信息已有先例，增量只可能是余边集合监督。|
|[P19](../../P19_legal_endpoint_loss/reports/P19_decision.md)|动态合法集合的条件归一化。相对普通端点损失无可靠增益。|预测余边多重集合，不重定义原 H1 的合法概率。|
|[P20](../../P20_multiview_contrastive_cpu/reports/P20_decision.md)|历史等价视图经双向 StructureMatcher 认证。检索 R@1 增加，但强同组成干扰项及增量条件信号未过门。|以关系标签及部分图内容对齐，不用全局结构向量相似度。指标不同，不能用当前探针宣布性能超过 P20。|
|[P26](../../P26_dataset_reconstruction/reports/P26_decision.md)|A 分组与快照条件；完整作者双属性标签未闭合。|只选 P27/P29 后继合约内的 A_train/A_val，形成能快照及晶系。|
|[P29](../../P29_serialization_cfg/reports/P29_equivalent_view_audit.md)|重核历史锚、两向结构匹配、11 对冲突和旁路测试撞组隔离。|几何认证和文字锚保持，另证周期电压图同构和相同前缀内容。|
|[P30](../../P30_constrained_curriculum/reports/P30_C2_algorithm_audit.md)|增量词法、查询合法 mask、闭合预算。|保持 C2，只读 mask 并测试与 P18 提交相同。|
|[P35](../../P35_factorized_structured_head/reports/P35_decision.md)|当前边 U/V 指针和周期分类，端点显著弱于原头。|未来多个关系的无序多重集合。若最终只做 R2/BCE，属于已有链路预测适配，独立性弱。|
|[P41](../../P41_coarse_to_fine_generation/reports/P41_decision.md)|粗结构计划控制组成与真实长度后未见可靠增量。|本轮离线控制完整计数，并独立比较可部署的计数 vs 图前缀，余边标签不只包含结构大小。|
|[P43](../../P43_structured_sequence_research/reports/P43_decision.md)|完整边事件去噪和层次事件分词。|前缀不含任何未来事件；余边集合无序。既有结构单元训练大方向相近。|
|[P49](../../P49_sequential_mtp/reports/P49_decision.md)|顺序 MTP，Teacher Forcing，下游 STOP。|同一未来集合不因边槽顺序重排改变，不用真未来 token 作为图特征。|
|[P50](../../P50_mtp_future_supervision_research/reports/P50_final_decision.md)、[P51](../../P51_mtp_forensic_audit/reports/P51_decision.md)、[P52](../../P52_top_fp32_precision/reports/P52_decision.md)|TOP、MuToR、LightMTP 及 TOP FP32 未通过生成整体准入。FP32 精度恢复，但原生 NLL 与结构产出退化。|本轮机制不再拟合 Token 排序，也不替换标准 K=2。只测图关系目标与因果信息。|
