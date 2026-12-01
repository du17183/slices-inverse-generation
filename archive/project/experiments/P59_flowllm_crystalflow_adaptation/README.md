# P59 FlowLLM / CrystalFlow 几何精修适配

**STOP。P60 GPU Pilot 未放行，当前候选不作为论文第二核心算法。** compute-2 CPU 实验已完成，GPU 用量 0 GPU·h。已核验原生几何配对、作者权重最小实例和拓扑保持反例。

| 证据 | 结果 |
|---|---|
| P26 数据 | 2,379/2,379 CIF 原始字节核验。冻结的 61 个 train/validation 工程样本，未解析 test 几何 |
| 真 SLI2Cry 初始几何 | Stage 2 完成 60/61。参考整数映射 59/61，严格配对 39/61，训练 28/42、验证 11/19 |
| 多解与拓扑 | 50/59 参考图存在多个正手性节点对应。cif_1879 两端通过，三个中间时刻均出现 EconNN 邻居边变化 |
| 数值和复现 | 本地 12/12。FlowMM 数值函数 CODE VERIFIED，完整作者模型/FlowLLM BLOCKED。CrystalFlow 严格加载并执行两个官方采样单例，各 100 次 forward；作者数据单例未匹配参考。状态 PARTIALLY REPRODUCED |
| 传统几何对照 | 7/7 原生 Stage 3 BFGS 收敛并匹配参考，6/7 保持 Stage 2 的原生图。小队列而非学习方法性能 |
| 科学边界 | 参考图条件和拓扑保持分别验证。未训练几何流，未计算新 DFT 或论文规模指标 |

【已直接核查】固定 SLICES 图输入保留了整数边数组，但无法从这一点推出沿几何路径重提的图不变。【由数据推断】严格配对覆盖、多解规约、可行路径和同起点独立增量均未形成可放行证据。论文可记录该反例和本次覆盖分母。

## 报告

| 内容 | 文件 |
|---|---|
| 历史与入口 | [历史基线](reports/P59_historical_baseline_audit.md) · [生成链](reports/P59_existing_generation_pipeline.md) |
| 作者论文、源码与资产 | [FlowLLM](reports/P59_flowllm_source_audit.md) · [FlowMM](reports/P59_flowmm_source_audit.md) · [CrystalFlow](reports/P59_crystalflow_source_audit.md) · [其他晶体方法](reports/P59_related_crystal_generation_audit.md) · [许可证与权重](reports/P59_license_and_checkpoint_audit.md) |
| 数据和几何配对 | [数据清点](reports/P59_slices_geometry_data_audit.md) · [SLI2Cry 实测](reports/P59_sli2cry_pairing_audit.md) · [映射](reports/P59_atom_mapping_audit.md) · [覆盖](reports/P59_training_pair_coverage.md) · [泄漏核查](reports/P59_data_leakage_audit.md) · [性质来源](reports/P59_property_provenance.md) |
| 数学与保持约束 | [联合流](reports/P59_topology_conditioned_flow_math.md) · [晶格](reports/P59_lattice_flow_design.md) · [周期坐标](reports/P59_periodic_coordinate_flow.md) · [残差流](reports/P59_residual_geometry_flow.md) · [反例](reports/P59_topology_preservation.md) · [约束方案](reports/P59_geometry_constraint_candidates.md) |
| 复现与评价 | [FlowLLM/FlowMM 复现](reports/P59_flowllm_reproduction.md) · [CrystalFlow 复现](reports/P59_crystalflow_reproduction.md) · [阻塞及处理](reports/P59_reproduction_blockers.md) · [强基线](reports/P59_geometry_baseline_design.md) · [CPU 数学](reports/P59_cpu_math_validation.md) · [接口](reports/P59_geometry_interface_tests.md) · [统一评价](reports/P59_evaluation_protocol.md) |
| 判定 | [候选](reports/P59_innovation_candidates.md) · [新颖性](reports/P59_novelty_boundary.md) · [P60 门](reports/P59_P60_execution_plan.md) · [最终决定与 20 问](reports/P59_decision.md) · [逐指标汇总](reports/P59_experiment_summary.csv) |

## 审计与复查

[冻结门](configs/cpu_gate.md) · [原始协议](configs/user_protocol.md) · [前置 SHA](configs/PREREG_SHA256) · [全队列输入](data_audit/cohort.json) · [逐样本 CSV](data_audit/pair_coverage_rows.csv) · [逐样本 JSON](data_audit/stage2_results_v2.json) · [几何路径反例](geometry_pairs/cif_1879/five_point_path.json) · [失败与测试日志](logs/) · [已消费历史文件收据](data_audit/historical_inputs.csv) · [文件完整性](logs/integrity.json) · [作者来源](literature/sources.md) · [源码提交](configs/source_commits.tsv) · [全交付摘要](SHA256SUMS)

CPU 入口和脚本在 configs/、cpu_tests/。用现有 CPU Python 执行 `cpu_tests/verify_delivery.py` 可复核报告数量、冻结数据、历史输入以及官方输出身份。历史证据中 matched 已与原封存 SHA 对照，current-only 表示只有本轮前后的字节对照。SHA256SUMS 包含所有交付文件，排除 Git 内部数据、运行缓存和 Python 字节码。
