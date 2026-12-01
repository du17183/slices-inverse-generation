# P76 历史机制核查

以下为历史证据，样本、训练 Seed 和 C0/C2 分母各自沿用原报告。P76 将冻结 C2 作为主要推理策略，将 K2 Parallel MTP 作为训练目标对照。K2 指 SLICES 的多 Token 预测。

| 历史阶段 | 已直接核查 | 对 P76 的约束 |
|---|---|---|
| [P20 多视图对比](../../P20_multiview_contrastive_cpu/reports/P20_decision.md) | 多视图检索 R@1 相对增广对照 +44.07 pp。纯组成 R@1 已达 100%，验证集无同化学式不同结构对。生成收益未测。 | A3 以完整 SLICES 回归实数标签，避免让同一样本视图拉近就取得表面成功。A4 同组成负例需另验。 |
| [P21 连续条件](../../P21_condition_curriculum/reports/P21_decision.md)、[P17 Cross-Attention](../../P17_cross_attention/reports/) | 更换属性向序列的编码和注意力注入。P21 只确认粗粒度条件响应，正带隙近距优势未建立。P17 留存模型谱系。 | 固定正向条件接口，独立识别反向监督的贡献。 |
| [P26 数据](../../P26_dataset_reconstruction/reports/P26_decision.md)、[P27 预训练](../../P27_pretrain_transfer/reports/P27_decision.md) | A 为局部冻结开发集，B 为扩展外部结构，C 保留 Alex 来源疑点。P27 在单 Seed Pilot 后停止正式复验。 | 不把外部预训练数据当作已证明的 DFT 标签，也不改用混合语料。 |
| [P42 同组成](../../P42_composition_residual_identifiability/reports/P42_decision.md) | 27 个约分组成，29 对，组内极差中位数 .0131 eV/atom，最大 .0678。方法级来源未闭合。 | 属性 Head 易学化学式。组内小差可能落入口径误差，要求独立组内排序和配对条件交换。 |
| [P45–46 MTP](../../P46_mtp_k2_replication/reports/P46_decision.md) | P45 的 K3 在指定比较中 STOP。P46 的 K2 三 Seed 机制及终态结论 INCONCLUSIVE，有明确预算和实际解码对照。 | A2 用已存 K2 parallel 配方，与 A3 比较额外监督的实际成本。 |
| [P47](../../P47_constraint_aware_mtp/reports/P47_decision.md)、[P48](../../P48_mtp_auxiliary_task_optimization/reports/P48_decision.md)、[P49](../../P49_sequential_mtp/reports/P49_decision.md) | 约束感知、主辅任务权衡、顺序式 MTP 各有 STOP。 | 隔离属性目标是否有用，先保持基础优化器和语言模型结构。 |
| [P50](../../P50_mtp_future_supervision_research/reports/P50_final_decision.md)、[P51](../../P51_mtp_forensic_audit/reports/P51_decision.md)、[P52](../../P52_top_fp32_precision/reports/P52_decision.md) | TOP、MuToR、LightMTP 未放行。TOP 精度修复被复核，P52 的首现排序门仍未通过。 | 监督局部指标、算子精度和真正生成增量需分别测，等时对照不能省略。 |
| [P63 EML](../../P63_eml_multiseed_mechanism_attribution/reports/P63_final_decision.md) | 锁定探针中 EML 与 Hard-Min 梯度相同。部署和机制门失败。 | 各任务梯度需要在同一参数和 Batch 上实测，表面损失变化不足以归因。 |
| [P64 WiSE-FT](../../P64_distribution_preserving_finetuning/reports/P64_final_decision.md)、[P65 评价](../../P65_evaluation_reliability_audit/reports/P65_research_decision.md) | WiSE-FT CONDITIONAL GO。温度 1.08 是同权重强基线。P65 记录 P0 的外部窗口误判、组成偏好、新颖性口径。 | A0-T 与 A0 都是必比项。联合产出按全部请求及冻结结构集合语义统计。 |
| [P68 条件 VAE](../../P68_conditional_transformer_vae/reports/P68_final_decision.md) | KL 及活跃维机制门失败，独立复验 STOP。 | A3 从同一确定性骨干读出结构，不增加随机潜变量。 |
| [P72](../../P72_fixed_budget_topology_coverage/reports/P72_final_decision.md)、[P75](../../P75_component_aware_reconstruction/reports/P75_final_decision.md) | P72 在 1,500 请求/臂下，合理唯一 492 对 1,237。固定 492 合理唯一时 E2 两臂均 492。P75 记录多分量、EOS 和 GFN-FF 工程工作。 | 第一贡献定位为单位请求的合理唯一产出。P76 隔离训练损失与原 C2 采样。不把 P75 修补混入正式臂。 |

【由数据推断】 BSP 的独立候选价值取决于在等算力下改善新颖、合理、唯一且满足可靠属性代理的联合产出，并在同组成或预注册配对分析中排除组成捷径。实现一个共享 Head 足以检验机制，尚不足以构成论文第二贡献。
