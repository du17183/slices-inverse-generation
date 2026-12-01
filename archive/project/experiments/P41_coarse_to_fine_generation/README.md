# P41　粗结构计划引导层次化 SLICES

**STOP。CPU 预测有信号，控制组成后的增量和采样中可用的闭合信号未过门。** 保留 Planner 和只读解码诊断。未运行冻结模型生成或新前向，实耗 **0 GPU·h**，P42 和 AdaLN 未放行。

| 准入 | 结果 |
|---|---|
| A 标签身份、原 CIF 回环 | PASS，2,085/2,085 |
| B 部署计划，加入形成能对比仅晶系 | PASS，联合 NLL 差 −.2668 [−.3354,−.1950] nat |
| B 控制组成+晶系；再控制长度 | FAIL，−.0098 [−.0344,+.0100]；−.0075 [−.0192,+.0035] |
| C 采样中增加边密度，控制长度和节点数 | FAIL，前缀 NLL 差 +.0010 [−.0015,+.0037] |
| D Oracle/Predicted/Permuted | 真生成未执行，40 组历史真 logits 的离线重打分已保存 |
| E M0 合法集与原模型接入 | CPU PASS，周期边标签阶段相对概率未改变 |
| F/G Pilot、质量、吞吐 | 未执行，实体收益未核查 |

【已直接核查】使用完整认证 Train 1,847 和 Validation 238，模型结果按晶体组重抽。C 的历史验证为 Route A 的 100 个 P30 形成能 C2 请求。仅 P40 归档 logits 在 CPU 读取供诊断。原实验和权重记录只读。 [14 项回答与结论](reports/P41_decision.md)

## 交付

- [粗标签](reports/P41_coarse_label_audit.md) · [Planner](reports/P41_planner_prediction.md) · [独立形成能增量](reports/P41_condition_increment_analysis.md)
- [闭合](reports/P41_plan_closure_analysis.md) · [历史长串](reports/P41_long_sequence_analysis.md) · [三种计划](reports/P41_oracle_predicted_plan_comparison.md)
- [解码接入](reports/P41_plan_decoder_interface.md) · [生成 Pilot 状态](reports/P41_frozen_generation_pilot.md) · [多样性](reports/P41_diversity_analysis.md) · [吞吐](reports/P41_throughput_analysis.md)
- [文献去重](reports/P41_novelty_audit.md) · [P42 设计和止损](reports/P41_P42_architecture_proposal.md) · [实验摘要](reports/P41_experiment_summary.csv)
- [冻结协议](config/prereg.md) · [预注册 SHA](config/PREREG_SHA256) · [结论 JSON](data/decision.json) · [训练及验证组](data/crystal_group_manifest.csv) · [计数标签](data/structural_plan_labels.csv)
- [Planner 指标、模型和 SHA](data/planner_results.json) · [输入及原权重 SHA](data/input_sha256.json) · [CPU 源码](src/) · [归档 SHA256](SHA256SUMS)

保留初次 CPU 脚本的 EOS 状态、数据 split 字段名和 M0 接口错误日志。修复仅涉及本轮代码与测试断言，冻结条件、样本与停止门保持原值。生产 Pilot 没有任何不完整预测或结构文件。原病例状态和未执行条目在报告中区分。 [日志](logs/)
