# P32 最小风险训练与结构感知多样化束搜索

**MRT STOP。Graph-aware DBS STOP。** 本轮完成单 Seed 的 MRT 真实训练和 800 条配对生成评价，以及图签名的 CPU 前置验证。两条路线均未达到扩大实验的门槛。当前结果支持继续使用冻结 C2 作为后续强对照。P32 暂未提供第二个可验证的核心算法贡献。

## A｜最小风险训练

【已直接核查】2,048 条候选中 1,918 条得到确定风险标签。训练／验证通过 197／29 个混合风险池。MLE、RFT 和 MRT 每臂均为 200 次更新、2,980 次序列曝光、531,190 个有效监督 Token。MRT 使用固定候选池并加成功样本 NLL 锚点。形成能代理只用于生成评价。

| 合理且唯一／100 请求 | 冻结模型 | MLE | RFT | MRT |
|---|---:|---:|---:|---:|
| C0 | 48 | 41 | 50 | 42 |
| C2 | 91 | 94 | 90 | 87 |

【由数据推断】MRT−RFT 在 C0 为 −8 pp（95% CI [−19.4, +3.1]），C2 为 −3 pp（[−11.2, +5.1]）。MRT 的留出风险从 0.52654 降至 0.51940，生成质量主终点没有达到收益门。C2 命中比 MLE 少 10 pp，超过保护线。MRT 在 C0 的几何指纹距离略高于 RFT，在 C2 略低，均通过 90% 保留门。两种解码中合理结构均通过去重，EOS 中位位置晚于各对照。每臂 100 条仅能说明本次未见明显集中或缩短。

## B｜结构感知束搜索

【已直接核查】在 64 Token、103 个候选池的 4,691 个结构对上，控制 Token 距离、节点数与组成后，偏相关为 0.0686（95% CI [0.0154, 0.1237]），低于冻结的 0.08 放行线。120 个因果对照验证签名只依赖当前前缀。标准 Token DBS 的 CPU 合同通过。Graph-aware DBS 未接入真实生成，结构多样性、相对标准 DBS 或 Greedy 的收益及吞吐均待验证。

## 交付与复查

| 内容 | 文件 |
|---|---|
| MRT 原理与标签 | [原文审计](reports/P32_mrt_source_audit.md) · [风险定义](reports/P32_mrt_risk_definition.md) · [候选池](reports/P32_mrt_candidate_pool_audit.md) |
| MRT 训练和生成 | [训练](reports/P32_mrt_training_results.md) · [同预算差值与区间](reports/P32_mle_rft_mrt_comparison.md) · [C0/C2](reports/P32_mrt_C0_C2_generation.md) |
| 标准 DBS 与前缀图 | [原文和代码](reports/P32_dbs_source_audit.md) · [签名定义](reports/P32_prefix_graph_signature.md) · [预测证据](reports/P32_graph_signature_predictive_value.md) |
| DBS 实验状态 | [标准实现合同](reports/P32_graph_dbs_implementation.md) · [生成对照状态](reports/P32_graph_dbs_generation_results.md) |
| 判定与横向指标 | [多样性](reports/P32_diversity_analysis.md) · [吞吐和 GPU 时间](reports/P32_throughput_analysis.md) · [决策与下一步](reports/P32_decision.md) · [CSV](reports/P32_experiment_summary.csv) |
| 复现材料 | [候选逐行身份](data/mrt_candidate_manifest.csv) · [目标条件](data/condition_manifest.json) · [风险标签](data/risk_labels.json) · [前缀快照](data/prefix_graph_snapshots.json) · [运行](runs/) · [源码](src/) · [日志](logs/) · [SHA256](SHA256SUMS) |

【已直接核查】compute-1 GPU 3 单卡计时约 0.126 GPU·h，两段退出时未见该卡残留计算进程。历史依赖 SHA 复核通过。未扩到 Seed 43/44，未执行两方向联试。形成能为代理评估。统计区间只覆盖 Seed 42 的生成请求与结构簇。
