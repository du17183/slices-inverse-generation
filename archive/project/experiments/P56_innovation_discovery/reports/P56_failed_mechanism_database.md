# 历史失败机制与去重

| 阶段 | 修改处 | 机制或观测 | 失败或欠缺 | 历史归档 | 来源 |
| --- | --- | --- | --- | --- | --- |
| P17 | 骨干条件 | Cross-Attention＋Dynamic Gate | 固定插层和 500 更新未通过联合条件门 | STOP | [历史来源](../../../experiments/P17_cross_attention/reports/P17_decision.md) |
| P18 | 注意力 | 按已见图构造 bias，因果合同成立 | 真实端点概率质量门失败 | STOP | [历史来源](../../../experiments/P18_graph_attention_cpu/reports/P18_decision.md) |
| P19 | 损失 | 合法端点条件归一化 | 普通端点加权下独立增益不足 | STOP | [历史来源](../../../experiments/P19_legal_endpoint_loss/reports/P19_decision.md) |
| P20 | 表示 | 认证几何等价视图，全局检索改善 | 组成匹配负例和条件信息门未过 | STOP | [历史来源](../../../experiments/P20_multiview_contrastive_cpu/reports/P20_decision.md) |
| P21 | 条件及课程 | 目标编码和 EOS 难度有开发信号 | 非零带隙近距优势未建立 | 交 P22 | [历史来源](../../../experiments/P21_condition_curriculum/reports/P21_decision.md) |
| P22 | 条件及课程 | 非零带隙 RBF、EOS 难度 | 前者未胜同参数控制，后者离线有增量 | RBF STOP，EOS 交 P30 | [历史来源](../../../experiments/P22_rbf_eos_curriculum/reports/P22_decision.md) |
| P24 | 数据及课程 | ICL-SC 长序列 NLL 局部改善 | 统一曝光后优势反转，Rho-1 无参考 | STOP / BLOCKED | [历史来源](../../../experiments/P24_nlp_training_algorithms/reports/P24_decision.md) |
| P25 | 训练样本 | LESS 梯度选择、认证错误 Unlikelihood | 高 loss 控制与生成门失败 | STOP | [历史来源](../../../experiments/P25_data_selection_unlikelihood/reports/P25_decision.md) |
| P27 | 预训练 | 现有快照局部迁移增益 | 等算力和双解码门未过 | P28 修复 C0 读出后仍 STOP | [历史来源](../../../experiments/P27_pretrain_transfer/reports/P27_decision.md) |
| P28 | 推理选择 | FUDGE、DMBR、KMBR | 结构强对照未过，属性独立代理不足 | STOP / BLOCKED | [历史来源](../../../experiments/P28_fudge_mbr/reports/P28_decision.md) |
| P29 | 增强及 CFG | 严等价替代序列改善视图泛化 | 生成门失败，形成能 CFG STOP | 数据保留 | [历史来源](../../../experiments/P29_serialization_cfg/reports/P29_decision.md) |
| P30 | 解码及课程 | 动态端点与闭合预算提高结构及吞吐 | 几何多样性保留 77.7%，课程门失败 | 固定 C2 强对照，历史整体 STOP | [历史来源](../../../experiments/P30_constrained_curriculum/reports/P30_decision.md) |
| P31 | 池搜索及偏好 | PoolDPP 对 Best-of-N 小几何优势 | 贪心和 k-Medoids 更强，DPO 数据门不足 | STOP / BLOCKED | [历史来源](../../../experiments/P31_dpp_dpo/reports/P31_decision.md) |
| P32 | 训练及束搜索 | MRT 与关系感知 DBS | 同预算 RFT 与束搜索强对照未过 | STOP | [历史来源](../../../experiments/P32_mrt_graph_dbs/reports/P32_decision.md) |
| P33 | 推理系统 | 精确投机 Token/s 1.258× | 合理唯一端到端 0.860× | 工程保留，论文新算法 STOP | [历史来源](../../../experiments/P33_exact_speculative_decoding/reports/P33_decision.md) |
| P34 | 搜索及强化 | MAP-Elites 质量多样性和 GRPO | 等预算 Fresh 或公平强对照未过 | STOP | [历史来源](../../../experiments/P34_mapelites_grpo/reports/P34_decision.md) |
| P35 | 输出层 | 指针与当前三元组分解 | 完整边 Top-1 −13.22 pp，端点退化 | STOP | [历史来源](../../../experiments/P35_factorized_structured_head/reports/P35_decision.md) |
| P36 | 离线蒸馏 | 约束教师 hard/soft KD | 非法质量改善未转移到合理唯一 | STOP | [历史来源](../../../experiments/P36_constrained_decoding_distillation/reports/P36_decision.md) |
| P37 | 在线蒸馏 | 教师和自身前缀在线训练 | 违法质量下降，实际生成护栏失败 | STOP | [历史来源](../../../experiments/P37_on_policy_distillation/reports/P37_decision.md) |
| P38 | 解码归因 | 复现 Token 与受控分支，EOS 有局部信号 | 几何差不能归于单段 | 只放行历史 P39 | [历史来源](../../../experiments/P38_token_level_diversity_attribution/reports/P38_decision.md) |
| P39 | 解码分叉 | EOS 边界双分支 | 几何增量 +.0054 的 CI 跨零，联合门失败 | STOP | [历史来源](../../../experiments/P39_eos_boundary_branching/reports/P39_decision.md) |
| P40 | 诊断及架构 | 冻结形成能条件影响似然 | 同组成结构增量不足 | 粗计划交 P41 | [历史来源](../../../experiments/P40_condition_hierarchical_generation/reports/P40_decision.md) |
| P41 | 层次生成 | 粗结构计划离线预测 | 强组成和长度对照后未过 | STOP | [历史来源](../../../experiments/P41_coarse_to_fine_generation/reports/P41_decision.md) |
| P42 | 标签可辨识 | 同组成结构残差 | 同组成结构证据规模有限 | 现有残差 STOP | [历史来源](../../../experiments/P42_composition_residual_identifiability/reports/P42_decision.md) |
| P43 | 分词及预训练 | 事件打包和完整事件去噪 CPU 信号 | 事件头无增量，待生成 | 交 P44 | [历史来源](../../../experiments/P43_structured_sequence_research/reports/P43_decision.md) |
| P44 | 预训练 | 完整事件去噪，恢复任务通过 | NLL 和生成门失败 | STOP | [历史来源](../../../experiments/P44_grammar_aware_event_denoising/config/decision_contract.md) |
| P45 | 训练 | 标准 K3 和事件对齐 MTP | 下游联合门失败，混合架构仅设计 | K2 交 P46 | [历史来源](../../../experiments/P45_advanced_sequence_architecture/reports/P45_decision.md) |
| P46 | 训练 | 标准 K2 C2 +9.67 pp，三 Seed 同向 | C0 −4.20 pp，多项护栏不齐 | INCONCLUSIVE，保留强基线 | [历史来源](../../../experiments/P46_mtp_k2_replication/reports/P46_decision.md) |
| P47 | 训练 | 按冻结非法质量分位加权 H2 | 无独立优势，成本比 1.259 | STOP | [历史来源](../../../experiments/P47_constraint_aware_mtp/reports/P47_decision.md) |
| P48 | 训练 | 梯度投影和固定权重敏感性 | 阶段调度和投影未过 | W3 开发强基线 | [历史来源](../../../experiments/P48_mtp_auxiliary_task_optimization/reports/P48_decision.md) |
| P49 | 训练 | 顺序辅助预测 | 局部 NLL 与生成端点脱节 | STOP | [历史来源](../../../experiments/P49_sequential_mtp/reports/P49_decision.md) |
| P50 | 训练 | TOP、MuToR、LightMTP 等预算序列 | 强控制和生成护栏未过 | STOP | [历史来源](../../../experiments/P50_mtp_future_supervision_research/reports/P50_final_decision.md) |
| P51 | 取证 | TOP 确有精度碰撞 | 仅支持固定窗口的精度复核 | 交 P52 | [历史来源](../../../experiments/P51_mtp_forensic_audit/reports/P51_decision.md) |
| P52 | 训练 | TOP FP32 修复 | 排序和生成仍未过 | STOP | [历史来源](../../../experiments/P52_top_fp32_precision/reports/P52_decision.md) |
| P53 | 图预测 | 弱基线 AP +.1351 | 前缀覆盖 2.59%，全关系集合困难 | 历史条件放行 CPU | [历史来源](../../../experiments/P53_periodic_graph_relation_prediction/reports/P53_decision.md) |
| P54 | 图预测 | 因果可见图和有证周期变换 | 强控制后四阶段无实际增量 | STOP | [历史来源](../../../experiments/P54_incremental_periodic_relation/reports/P54_decision.md) |
| P55 | 归因 | 高压原始分层正，完整控制三 Seed 反向 | H2 与真实轨迹无跨臂解释力 | CTAP STOP | [历史来源](../../../experiments/P55_constraint_triggered_mtp/reports/P55_decision.md) |

六条禁重规则。C2 mask 保持原语义；条件发展不重写 P17 或 P22；Graph Bias、Pointer Head 和条件合法归一化对应 P18、P35、P19；表示线禁纯图向量对比和未来图完成；搜索线禁简单 DPP/MBR/DBS、投机、MAP-Elites、EOS 双分叉和用更多样本作为算法；训练目标固定原始 NTP 或原冻结 K=2 作对照，退出 P45–P55 的任务权重、注册、周期图辅助目标。

P46 的 +9.67 pp 是固定最近实验臂的 C2 正向结果，C0 −4.20 pp，历史整体 INCONCLUSIVE。P30 结构产出增量与几何保留 77.7% 同时进入证据库，不能只保留成功指标。
