# 历史保持方法核查

查阅 P27、P29、P36–37、P45–52、P63–65、P68 和 P76-X 的报告、已存权重及执行预算。项目中的已执行训练、诊断和方案分别列明。历史范围内未认证到针对本次固定起点、形成能、C2 及双代理协议的 LoRA、Adapter、EWC、L2-SP、Replay 或 KL 保持训练端点。P27 是另一种起点的冻结消融，P36/37 教师分布不同。检索包括这些目录的 reports、src 和训练配置，词项包括 peft、LoRA、adapter、freeze、selective、regularization、distillation、replay、merge、early stopping、EWC、L2-SP。其余未登记实验仍属未核查。

| 历史方向 | 已实际运行及预算 | 关键结果和局限 | 本轮用途 |
|---|---|---|---|
| P27 等算力预训练与冻结 | 21,680 外部训练条、1,141 外部验证条，Pilot 0.07725 GPU·h。另实测全冻结 5,120 个可更新参数与部分解冻 | 等总计算验证差 +0.0342，C2 合理唯一差 −1，原固定监督对照代理命中少 6。STOP_BEFORE_FORMAL | 说明迁移 NLL 不能代替生成。冻结起点及目的不同。[P27 决策](../../P27_pretrain_transfer/reports/P27_decision.md) |
| P29 等价增强和 CFG | 有实际单 Seed 训练。持卡分项未重新汇总 | 仅替代序列泛化 CONDITIONAL GO，两类生成放行失败 | 有限数据泛化背景，禁止把原增强换名重做。[P29 决策](../../P29_serialization_cfg/reports/P29_decision.md) |
| P36、P37 C2 知识蒸馏 | 单训练 Seed，96/128 请求每臂每解码，合计持卡分别 0.07677/0.15982 GPU·h | 固定或在线教师合同工程可行，端点未达标，严格等 GPU 未完成 | 教师是约束后的指导分布。只读 KL 漂移和保持冻结未掩码分布是不同问题。[P36 决策](../../P36_constrained_decoding_distillation/reports/P36_decision.md) · [P37 决策](../../P37_on_policy_distillation/reports/P37_decision.md) |
| P45 K3 / Event-Aware | Seed42、2,000 更新每臂 | 标准 K3 停止。EA 有验证信号但生成门失败 | 暂不重复增加预测跨度。[P45 决策](../../P45_advanced_sequence_architecture/reports/P45_decision.md) · [训练预算](../../P45_advanced_sequence_architecture/reports/P45_training_budget.md) |
| P46 标准 K2 | 三 Seed 各臂 2,000 步，训练持卡 0.42330 GPU·h，累计 1.33698 GPU·h | 原裁决 INCONCLUSIVE。等时 C2 有受限正向结果，部分辅助标签和其他解码守卫仍有限 | 强训练对照。其生成能力保持需与额外监督、时间和概率扩散区分。[P46 决策](../../P46_mtp_k2_replication/reports/P46_decision.md) · [预算](../../P46_mtp_k2_replication/reports/P46_compute_budget.md) |
| P47 C2-aware MTP | 实际运行 0.53773 GPU·h | C0 和 C2 放行及新颖性护栏失败 | 暂不复跑。[P47 决策](../../P47_constraint_aware_mtp/reports/P47_decision.md) |
| P48 主辅梯度优化 | 固定权重和诊断 0.27975 GPU·h。无 GP/S 新训练 | 两种训练方向均未通过诊断门 | 负余弦本身不足以决定梯度投影。[P48 决策](../../P48_mtp_auxiliary_task_optimization/reports/P48_decision.md) |
| P49 顺序 MTP | 七个权重，每单元 500 请求，合计 0.37915 GPU·h | 生成主门失败 | 暂不复跑。[P49 决策](../../P49_sequential_mtp/reports/P49_decision.md) |
| P50–52 TOP / MuToR / LightMTP | P50 14,000 请求、0.895709 GPU·h。P51 专项复核。P52 1.43496 GPU·h（训练租约 1458.571 秒） | FP16 首现排序并列确认为精度问题。P52 FP32 修复后仍无首现学习与生成放行 | 不把数值修复或已有近似重复当创新。[P50](../../P50_mtp_future_supervision_research/reports/P50_final_decision.md) · [P51](../../P51_mtp_forensic_audit/reports/P51_decision.md) · [P52](../../P52_top_fp32_precision/reports/P52_decision.md) |
| P63 EML | 三次 EML 训练 0.10840 GPU·h，18 个训练租约 0.68709，全流程 1.96456 | 标准形式复现和机制均失败 | 不据理论等价性扩大训练。[P63 决策](../../P63_eml_multiseed_mechanism_attribution/reports/P63_final_decision.md) |
| P64 WiSE-FT / 早停 / 模块恢复 | 已有权重后处理。无训练更新。9,700 开发和轨迹请求、18,000 正式请求，1.198245 GPU·h | WiSE-FT 曾恢复部分库外产出。固定温度、早停和代理评价门限制独立收益 | 需要比 A3 早停、A4 温度和 A5 融合更强的证据。[P64 判定](../../P64_distribution_preserving_finetuning/reports/P64_final_decision.md) |
| P65 评价 | 重审既有生成及参考库。核查 P0 性质和训练暴露 | 属性条件控制 INCONCLUSIVE，P0 有独立结构信息仍保留代理身份 | 继续使用冻结定义。跨谱系库 23,583 不视作共同实际训练库。[P65 判定](../../P65_evaluation_reliability_audit/reports/P65_research_decision.md) |
| P68 CVAE | 单 Seed 501，实际合计 0.326047 GPU·h | 潜变量的 KL 与活跃维均失败。严格库外差 −2.20 pp | 不将更复杂结构优先于真实生成验证。[P68 判定](../../P68_conditional_transformer_vae/reports/P68_final_decision.md) |
| P76-X BSP | 四臂各 2,000 步，5,000 请求，累计 0.8488 GPU·h | 反向表征改善，联合产出未达放行。等算力相对 MLE 双代理分向 | 同起点原始端点作为 P77 直接对照。[P76-X 判定](../../P76X_bsp_exploratory_pilot/reports/P76X_final_decision.md) |

## WiSE-FT 具体边界

权重插值把微调任务增量乘以 α，因此直接缩小相对起点的参数位移。它可能保留部分旧分布、减轻过强适配，但概率分布并非线性插值。历史正式 C2 严格库外率 WiSE-FT 88.87%，高于 MLE 73.07% 和 K2 86.13%，低于普通早停 89.20% 与强温度 90.60%。相对冻结的代理联合增加 0.27 pp，族区间 [−0.86, 1.47]，没有通过总体收益门。第 250、500、1000、1500 步已在历史开发面板比较。KS1000 固定后进入正式早停对照。开发 Step 500 的 K2 库外 91.00%，与融合 K25 的 91.33% 接近，联合产出 27.00% 对 21.33%。这些值来自独立于 P77 的历史面板，不能拼入 P77 的效应计算。[早停比较](../../P64_distribution_preserving_finetuning/reports/P64_early_stopping_comparison.md) · [融合开发](../../P64_distribution_preserving_finetuning/reports/P64_wiseft_development_results.md)

P64 实际做过整组属性投影/序列更新恢复。仅保留属性更新使 raw KL 接近零，联合产出和跨源护栏仍未放行。P77 的单块因果干预需要先出示额外的层集中证据。L2-SP 和任务分布保持属于当时的预案或倒推解释。[P64 模块恢复](../../P64_distribution_preserving_finetuning/reports/P64_module_restoration_analysis.md) · [P64 源码与方法](../../P64_distribution_preserving_finetuning/reports/P64_source_code_audit.md)
