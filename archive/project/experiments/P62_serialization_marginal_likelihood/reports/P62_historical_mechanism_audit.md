# 历史机制复核

| 阶段 | 与 P62 的关系 | 已核查记录 |
| --- | --- | --- |
| P20 | 官方随机视图 + 双向几何核查，多视图对比学习停止。 | [证书源码](../../P20_multiview_contrastive_cpu/src/views.py) · [判定](../../P20_multiview_contrastive_cpu/reports/P20_decision.md) |
| P26/P27 | 先按晶体组隔离，P27 在 1,903 个旧祖先训练结构上做准入筛查。P62 只复用已筛的 1,847 个监督训练组，保守新颖参考包含旧 1,903 组。 | [P26 数据](../../P26_dataset_reconstruction/reports/P26_dataset_A_manifest.csv) · [P27 锁](../../P27_pretrain_transfer/data_manifest/data_lock.json) |
| P29 | 官方全随机 SLICES 视图由 P20 生成，P29 在此基础上隔离几何风险。P62 固定节点声明和周期基，只排列完整边。 | [P29 认证](../../P29_serialization_cfg/src/views29.py) · [判定](../../P29_serialization_cfg/reports/P29_decision.md) |
| P30/P35 | 冻结前缀动态节点与闭合预算，结构化预测头没有独立收益。P62 无预测头更改。 | [P30 Mask](../../P30_constrained_curriculum/src/mask30.py) · [P35 判定](../../P35_factorized_structured_head/reports/P35_decision.md) |
| P43/P44 | P43 提供无损事件回环，P44 用整事件去噪监督后停止。P62 保留事件边界但用原自回归训练。 | [解析器](../../P43_structured_sequence_research/scripts/event43.py) · [P44 判定](../../P44_grammar_aware_event_denoising/reports/P44_decision.md) |
| P46/P48 | K2 是通用辅助监督。W3 是开发选出的固定权重。P62 不叠加该机制。 | [P46 结果](../../P46_mtp_k2_replication/reports/P46_generation_results.md) · [P48 判定](../../P48_mtp_auxiliary_task_optimization/reports/P48_decision.md) |
| P53/P54 | 旧方法增加周期关系预测。P62 的事件依赖用于选择监督顺序。 | [P53](../../P53_periodic_graph_relation_prediction/reports/P53_decision.md) · [P54](../../P54_incremental_periodic_relation/reports/P54_decision.md) |
| P57 | GA-SRM 工程检测通过，但实际候选后来停止。P62 改排列以减少有效依赖距离，保留原主干。 | [工程阶段](../../P57_grammar_addressed_ssm_memory/reports/P57A_decision.md) |
| P60/P61-C | 改遮蔽去噪与采样约束的路线停止。P61-C 实际预算新增 A0/A4/A5=245/208/157。P62 改训练数据顺序与目标。 | [P60](../../P60_structure_aware_discrete_diffusion/reports/P60_decision.md) · [P61-C](../../P61C_structure_constrained_joint_denoising/reports/P61C_decision.md) |

## P29 的可比范围

【已直接核查】P20 的来源生成器是策略 4 的 structure2randomSLICES。核查中按元素对齐节点、同步端点编号，比较边多重集，边反向时取负平移向量，记录重编号和边排序。源码证据支持等价边方向变化引起的坐标标签符号改变。没有证据显示实验主动扫描不同整数晶胞基底。P29 还逐候选检查原生词表、周期图 witness、训练/验证边界、首尾视图等长、双向几何匹配和跨组匹配，隔离 11 对非传递几何异常，1,734/1,847 组有准入替代视图。

【已直接核查】相对规范序列训练，P29 A2 替代视图 NLL 4.78098→2.34810 nat/token，规范 NLL 1.49567→1.67220。C2 合理唯一 21/24→14/24，配对差 −29.17 pp [−50.00,−8.33]，C0 同为 2/24。动态相对固定随机的正向 C2 点差 3/24，其区间跨零。其它属性、多样性与终态指标使用原报告口径。P62-A1 使用固定节点声明的完整边事件重排，是窄等价操作。P62-B1/B2/B3 共同使用这一批 view，目标消融单独识别。

【已直接核查】P46 合并三训练种子，K2 对等曝光 MLE 的 C2 合理唯一 +9.67 pp [4.64,14.69]，C0 −4.20 pp [−8.94,0.54]，近似等活跃时间 C2 +8.80 pp [1.63,15.97]。对冻结 M0 的 C2 训练集外合理唯一 −8.67 pp [−16.21,−1.13]。K2 整体为 INCONCLUSIVE。P48 W3 当前只作外部配置参照。

[原随机源码](../../P20_multiview_contrastive_cpu/src/views.py) · [认证与历史隔离](../../P29_serialization_cfg/data/view_lock.json)

## 曾有直接收益的候选与对应基线

| 历史候选 | 该轮同口径基线→候选 | 后续角色 |
| --- | --- | --- |
| P16 C2 | C0 的合理结构 101/300→244/300，差 +47.7 pp [42.7,52.7]。P30 独立同工位 77.24→173.89 个合理唯一/分钟，P30 组合几何距离 0.4512→0.3508。 | 第一算法候选。几何覆盖与并行配置决定论文措辞边界。 |
| P46 K2 | 三训练 Seed 合并等曝光 MLE 的 C2 合理唯一 1193/1500→1338/1500，C0 为 825/1500→762/1500。C2 训练集外 923/1500→1205/1500，冻结 M0 为 1335/1500。 | 证据最强的外部训练对照。跨训练 Seed C2 局部收益与总体 INCONCLUSIVE 同时保留。 |
| P48 W3 | 开发原始表的标准 MTP C2 合理唯一率 97.00%→98.33%；区间跨零。 | 仅外部强基线。 |
| P29 动态随机增强 | 替代视图 NLL 4.781→2.348，C2 合理唯一 21/24→14/24。 | 训练拟合信号。P62 用严格同视图的普通增强对照隔离目标贡献。 |
| P39 EOS 双分支 | 同前缀自然续写合理唯一 188→213，等预算独立重抽 220。 | 局部改善但预算对照及几何边界不足，历史 STOP。 |

[证据 P16](../../P16_constraint_validation/reports/P16_independent_validation.md) · [P30](../../P30_constrained_curriculum/reports/P30_decision.md) · [P46](../../P46_mtp_k2_replication/reports/P46_generation_results.md) · [P48](../../P48_mtp_auxiliary_task_optimization/reports/P48_generation_results.md) · [P29](../../P29_serialization_cfg/reports/P29_decision.md) · [P39](../../P39_eos_boundary_branching/reports/P39_decision.md)
