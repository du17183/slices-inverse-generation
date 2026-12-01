# MECHANISM UNRESOLVED

| 预算 | 实验臂 | 末 50 更新主 NLL | 末 50 更新 H2 NLL | 主 Token | H2 Token |
| --- | --- | --- | --- | --- | --- |
| B1 | MLE-821 | 0.7563 | 未记录 | 9199116 | 0 |
| B1 | K2-821 | 0.7907 | 0.8794 | 9199116 | 9135116 |
| B1 | MLE-822 | 0.7504 | 未记录 | 9200197 | 0 |
| B1 | K2-822 | 0.7867 | 0.8756 | 9200197 | 9136197 |
| B1 | MLE-823 | 0.7588 | 未记录 | 9207909 | 0 |
| B1 | K2-823 | 0.7948 | 0.8838 | 9207909 | 9143909 |
| B2 | MLE-821 | 0.9526 | 未记录 | 2000000 | 0 |
| B2 | K2-821 | 0.9994 | 1.1327 | 2000000 | 1986080 |
| B2 | MLE-822 | 0.9406 | 未记录 | 2000000 | 0 |
| B2 | K2-822 | 0.9866 | 1.1205 | 2000000 | 1986080 |
| B2 | MLE-823 | 0.9448 | 未记录 | 2000000 | 0 |
| B2 | K2-823 | 0.9903 | 1.1259 | 2000000 | 1986112 |
| B3 | MLE-821 | 0.8410 | 未记录 | 5047937 | 0 |
| B3 | K2-821 | 0.8815 | 0.9875 | 4726580 | 4693780 |
| B3 | MLE-822 | 0.8683 | 未记录 | 5048704 | 0 |
| B3 | K2-822 | 0.8975 | 1.0030 | 4725568 | 4692672 |
| B3 | MLE-823 | 0.8615 | 未记录 | 5025514 | 0 |
| B3 | K2-823 | 0.9096 | 1.0141 | 4697736 | 4665064 |

| P81 实验臂 | 训练方法 | 固定步 | 验证 NLL | 开发 ALIGNN 联合率% |
| --- | --- | --- | --- | --- |
| D1 | MLE | 2000 | 0.783496062295949 | 63.0 |
| D2 | K2 | 2000 | 0.8184121284475927 | 71.0 |

| P82 预算快照 | 更新步 | 验证 NLL |
| --- | --- | --- |
| MLE-821 | 2000 | 0.7897 |
| K2-821 | 2000 | 0.8162 |
| MLE-822 | 2000 | 0.7844 |
| K2-822 | 2000 | 0.8108 |
| MLE-823 | 2000 | 0.7882 |
| K2-823 | 2000 | 0.8186 |

NLL 按相应真实监督 Token 加权。只有 B1/B2 同一 Seed 的训练前缀曝光量匹配。B3 比较实际训练时钟，K2 辅助算量会改变可以完成的更新数。验证集 NLL 见 P82 记录，其中等 Token 和等时点缺逐位置验证 NLL。联合产出使用生成后的结构去重与属性代理，NLL 只描述训练拟合。

P82 的辅助头预测 t+2，较远预测距离不在该训练合同内。P55 的已存 H2 拆分比较了角色、压力、EOS 阶段。H2 −NLL 与 H1 收益的 Spearman 仅 0.0020、0.0161、0.0121，控制混淆后的 H2 关联及高压额外项区间跨零。P55 已否决把这批相关性作为固定位置辅助加权的依据。P82 日志未按位置保存 H2 损失，无法把 P83 生成差归因于某位置或预测距离。亮点可能来自额外辅助目标或正则化，两者在设计中没有拆开。

[P55 H2 逐层诊断](../../P55_constraint_triggered_mtp/reports/P55_h2_auxiliary_analysis.md) · [P81 学习曲线](../../P81_supervised_data_scaling/reports/P81_learning_curves.csv) · [P82 损失和持卡](../../P82_large_scale_conditional_control_replication/reports/P82_training_and_checkpoint_selection.md)。

| 阶段 | 已存裁决或首项结论 |
| --- | --- |
| [P45](../../P45_advanced_sequence_architecture/reports/P45_decision.md) | **标准 K3 为 STOP。** 固定一组训练 Seed 的全部端点完整保存。EA1 已执行，相对标准 K=3 的判定为 STOP。 Mamba Hybrid 和 Latent Generation 只到技术研究与设计，未训练。论文创新仍取决于严格的实际端点收益和独立训练 Seed 的复核，而非开源方法迁移。 |
| [P46](../../P46_mtp_k2_replication/reports/P46_decision.md) | # P46 最终判定｜INCONCLUSIVE |
| [P47](../../P47_constraint_aware_mtp/reports/P47_decision.md) | # P47 最终判定｜STOP |
| [P48](../../P48_mtp_auxiliary_task_optimization/reports/P48_decision.md) | **STOP，未进入新算法的独立 Pilot。** 固定权重敏感性和真实梯度诊断已完成。两种机制均未同时满足各自的冻结放行条件。 |
| [P49](../../P49_sequential_mtp/reports/P49_decision.md) | **STOP**。Seed 42，7 个权重 × 两个 C0/C2 单元 × 每单元 500 条。 |
| [P50](../../P50_mtp_future_supervision_research/reports/P50_final_decision.md) | # P50 最终判定 STOP |
| [P51](../../P51_mtp_forensic_audit/reports/P51_decision.md) | **TOP 数值问题已证实，建议只申请一次固定窗口的精度修复 Pilot。MuToR R5_clock 不放行独立 Seed。LightMTP-C 正式归档。P50 原 STOP 保留。** |
| [P52](../../P52_top_fp32_precision/reports/P52_decision.md) | **C · STOP**。预注册首现排序学习门未过。保留生成和分 Seed 证据，关闭当前精度修复路线。 |
| [P53](../../P53_periodic_graph_relation_prediction/reports/P53_decision.md) | **CONDITIONAL GO。仅继续 CPU 标签及目标验证，GPU Pilot 未放行。** 可保留因果图补全的 CPU 证据。当前未建立硕士论文第二核心算法。 |
| [P54](../../P54_incremental_periodic_relation/reports/P54_decision.md) | **STOP。P55 GPU Pilot 不放行。** 旧早期门 FAIL。R2 相对强基线没有通过任何固定位置的预写效应门，当前增量关系监督路线停止。 历史 P53、P46 判定均保留。 |
| [P55](../../P55_constraint_triggered_mtp/reports/P55_decision.md) | **STOP。P56 新算法训练未放行。** 已测证据没有同时支持三个 Seed 的独立约束交互及特异 H2 转移。关闭当前 CTAP-MTP 路线。 P46 的三 Seed C2 局部增益和冻结 INCONCLUSIVE 保留。 |
| [P56](../../P56_innovation_discovery/reports/P56_decision.md) | **CONDITIONAL GO。先核验 H5 的生产接入，不放行 P57 单 Seed 正式训练。** 第一顺位 A5 语法寻址的 SSM 残差记忆。第二顺位 C1 双预算瓶颈调度。两者作用于不同阶段。B 线覆盖不足，归档。现有证据未建立第二核心算法。 |
| [P57-A](../../P57_grammar_addressed_ssm_memory/reports/P57A_decision.md) | **H20 工程门通过，可以申请 P57-B 单 Seed Pilot。** compute-2 物理 GPU 0，UUID `GPU-REDACTED`，4 次累计持卡 107.25 秒，0.029791 GPU·h。 |
| [P57-B](../../P57_grammar_addressed_ssm_memory/P57B/reports/P57B_decision.md) | **预注册联合门未通过，关闭 P58。** compute-2 物理 GPU 0 共 1562.75 秒，0.434097 GPU·h。 |
| [P58](../../P58_adaptive_compute_allocation/reports/P58_decision.md) | **STOP。历史日志不支持固定实测 GPU 预算的 Prefix 闭环回放，不放行 P59。** |
| [P59](../../P59_flowllm_crystalflow_adaptation/reports/P59_decision.md) | **STOP。冻结本轮证据，P60 GPU Pilot 不放行。** 已完成真配对与官方最小 CPU 复现。独立决定项为严格配对不足、原子映射常见多解、原生提图中间实证换边、官方接口缺固定 SLICES 周期边，以及相对已有几何精修未得到独立机制证据。0 GPU·h。 |
| [P60](../../P60_structure_aware_discrete_diffusion/reports/P60_decision.md) | **STOP。P61 三 Seed 未放行。** 已完成真实单 Seed 端到端训练、4,000 条正式主/诊断生成、同后端结构评价和配对统计。累计 0.104313 GPU·h。弱证据不外推为离散扩散整体结论。 |
| [P61](../../P61C_structure_constrained_joint_denoising/reports/P61C_decision.md) | # STOP · P61-C 科学判定 |
| [P62](../../P62_serialization_marginal_likelihood/reports/P62_final_decision.md) | **TLS GO。EML GO。** |
| [P63](../../P63_eml_multiseed_mechanism_attribution/reports/P63_final_decision.md) | # P63 最终判定 · STOP |
