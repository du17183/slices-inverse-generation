# P82 · 第二创新点准入

| 方向 | 证据门或状态 | 是否放行 |
| --- | --- | --- |
| 属性条件感知训练 | scale, multi_weak, swap_weak | 暂不放行 |
| 分层条件注入 | 先确认同前缀边位置是否构成实际瓶颈 | 暂不放行 |
| 条件信息最大化 | 交换、真实NLL和多目标共同支持才考虑 | 暂不放行 |
| 属性感知结构监督 | 固定组成真实标签跨度不足 | 未放行 |
| 预训练能力保持 | scale | 暂不放行 |
| 规模自适应 MTP | seed_positive | 先确认跨规模交互 |

唯一建议为**同 D20000、同 C2 下确认标准 K2 的等预算收益**。独立选步的主窗口差为 +8.73 [-2.00, +19.46] pp，四目标宏平均差为 +4.79 [-13.59, +23.17] pp。此前的小数据 K2 和大数据单 Seed 实验无法区分数据、优化阶段及早停噪声。保留标准 K2 与原始 conditional MLE 作为直接成熟对照。最小下一实验首先在现有快照上对照固定步号、精确主 Token 与相同设备时间，用独立请求评估可复制性。若仍有一致正信号，再申请三个全新训练 Seed，只重复 D20000 MLE/K2。预先选定主窗口与等权宏平均，实际收益至少 +3 pp、训练 Seed 区间支持、P0 无反向且库外护栏通过，才讨论方法增量。该方向属于成熟基线复核，第二算法暂未定。

## 必要历史机制核对

| 历史实验 | 解决的机制 | 历史训练规模或实际对象 | 旧判定和可复用范围 |
| --- | --- | --- | --- |
| [P17 Cross-Attention/Gate](../../P17_cross_attention/reports/P17_decision.md) | 给条件增加注意力路径和门控 | 1,903 个历史组，除冻结臂外各 500 更新 | 当前插层未过联合条件与结构门。该配方的负结果保留。大数据前缀敏感度不足才提供新测试理由 |
| [P19 合法端点损失](../../P19_legal_endpoint_loss/reports/P19_frozen_backbone_pilot.md) | 对合法 U/V 集归一化并加辅助损失 | 冻结主干，两个局部头验证各 256 训练组，独立确认共 158 | CPU 对照未超普通端点加权。不是大数据形成能反馈缺陷的证据 |
| [P20 等价多视图](../../P20_multiview_contrastive_cpu/reports/P20_decision.md) | 图等价序列构造正例和表示对齐 | 原开发 1,903 组，CPU 冻结表征和对齐 | 正例充足，额外下游收益未通过。一个晶体的视图同义与置换真实属性的对比问题不同 |
| [P21 连续条件与课程](../../P21_condition_curriculum/reports/P21_decision.md) | 验证属性编码与图闭合课程 | 历史 P26/P27 局部标签资产，先审计带隙近距与形成能支持 | 当时有粗粒度响应，并未验证通用条件控制。先区分真实条件缺陷再考虑连续编码 |
| [P45 K3](../../P45_advanced_sequence_architecture/reports/P45_decision.md) · [P46 K2](../../P46_mtp_k2_replication/reports/P46_decision.md) | 标准未来 Token 辅助学习 | P27 A_train 的 1,847，P45 单 Seed，P46 有独立复验 | K3 STOP。K2 有局部 C2 好处，主要结论 INCONCLUSIVE。P82 仅复用成熟 K2 |
| [P47](../../P47_constraint_aware_mtp/reports/P47_decision.md) · [P48](../../P48_mtp_auxiliary_task_optimization/reports/P48_decision.md) · [P49](../../P49_sequential_mtp/reports/P49_decision.md) | 合法掩码、辅任务梯度诊断、顺序解码 MTP | 旧小数据合同或只读诊断。P48 未训练新臂 | 各固定配置未过端点或等价门。无依据重启全部变体 |
| [P50](../../P50_mtp_future_supervision_research/reports/P50_final_decision.md) · [P51](../../P51_mtp_forensic_audit/reports/P51_next_research_decision.md) · [P52](../../P52_top_fp32_precision/reports/P52_decision.md) | 未来监督展开到 TOP、MuToR、LightMTP，并验证精度差异 | 早期 1,847 标签基线及真实小规模对照 | 数值问题真实存在，最高精度修复的首现排序门仍失败。其科学效应边界有限 |
| [P76](../../P76_bidirectional_structure_property_mattergpt/reports/P76_final_decision.md) · [P76-R](../../P76R_bsp_evaluation_and_training/reports/P76R_final_decision.md) · [P76-X](../../P76X_bsp_exploratory_pilot/reports/P76X_final_decision.md) | 由结构回预测属性与正向生成联合 | P76/R 停在独立评价准入。P76-X 用 1,847 旧训练资产开展一个训练 Seed | P76/R 的 STOP 涉及评价限制，没有推断模型效果。P76-X 两代理的等算力方向不一，当前无独立正证据 |
| [P77](../../P77_finetuning_capability_retention/reports/P77_final_decision.md) · [P78](../../P78_independent_early_stopping_validation/reports/P78_final_decision.md) | 用学习曲线、普通早停和预训练保持机制诊断负迁移 | 旧小数据权重和独立生成复验 | 旧数据出现库外下降。P78 未放行 BSP/PCF。P82 用新大数据规模检验普通早停后的结构护栏 |
| [P79](../../P79_lora_low_resource_conditional_generation/reports/P79_final_decision.md) · [P80](../../P80_lora_k2_low_resource_replication/reports/P80_final_decision.md) | 全量与低秩的参数效率及数据效率 | 462 对 1,847 或独立的 25% 子集 | LoRA 的数据非劣门失败，P80 STOP。P82 保留全量标准参数基线 |

以上证据可以否定各历史锁定配方在其原合同下达到预设放行门。大样本据此只有标准训练规模与现行条件接口的证据，无法将旧失效一概归因于数据大小。所有原判定保留。


[裁决详情](P82_final_decision.md) · [条件交换](P82_condition_intervention_results.md) · [统计门](../configs/decision_rules.json)。
