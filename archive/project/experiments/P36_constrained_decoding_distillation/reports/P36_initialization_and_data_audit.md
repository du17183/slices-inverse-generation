# P36 初始化与隔离审计

【已直接核查】严格冻结 MatterGPT v4.0.2 的 Backbone、183 词 ASCII 空格分词和 415 宽度。P17 对应 M1 均是各自 P14 初始化后追加 500 步的工程检查点。Seed 42 strict CPU 加载并逐 tensor 比较。K0/Teacher 只做推理，K1–K4 每次从同一 seed 42 SHA 独立 strict 加载后更新。43 和 44 仅核验身份与复用保存状态做校准分析。[初始化代码](../../P24_nlp_training_algorithms/src/model24.py) · [配置词表和 SHA](../data/identities.json)

| Seed | SHA256 | 角色 |
| --- | --- | --- |
| 42 | ec952a4de9e207b4686e3ae16f195243f64dc3b0f88ebe1108aa63aaa8f5230e | Teacher、K0 与独立学生初始化 |
| 43 | 43e7c0daa1d9f098e19597cab46c56f4c5135d38f48c5c014e047854804cb088 | 预备身份核验与已有前缀校准 |
| 44 | abffc692e4a4227592e865bc9ef45b7fb8652391da30b4a4c100dbd635c532d1 | 预备身份核验与已有前缀校准 |

【已直接核查】P26 的入选 P27 形成能快照共 1847 个工程训练组、238 个验证组、238 个保留测试组。固定按训练形成能分位数与晶系分层抽 84 组、每组 4 条构造候选请求。独立验证用固定 24 个验证条件，每个四次配对抽样，及全部真实验证序列的教师前缀。Test 仅提供排除审计所需的结构与字符串身份。无 Test 生成、训练样本或终点评测。形成能值使用现有 MP-20 快照做工程条件，P26 没有逐标签计算方法闭合。代理值只用于结构的条件评价。[P26 数据决策](../../P26_dataset_reconstruction/reports/P26_decision.md) · [教师请求](../data/teacher_requests.json) · [验证请求](../data/validation_requests.json)

| 历史证据 | 本轮继承的边界 |
| --- | --- |
| P16 独立确认 C2 结构产出提升；单位服务产出门未过 | 共用冻结 C2，并独立比较学生 C0 和直接 C2 |
| P17 Cross-Attention STOP | 使用原生 M1，同初始化比较 |
| P27 等算力 STOP；P28 对其首 EOS 重新读取 | 固定训练池与新 C0 首 EOS 读出 |
| P30 在 9 个 checkpoint 上结构产出提升，几何多样性降低 | 单独报告结构多样性与分母 |
| P33 缓存采样分布一致 | 使用同一缓存实现，重新做本模型数值检查 |
| P35 Pointer 冻结头 STOP | 使用原生 LM Head |

[P16 判定](../../P16_constraint_validation/reports/P16_decision.md) · [P16 独立验证](../../P16_constraint_validation/reports/P16_independent_validation.md) · [P17](../../P17_cross_attention/reports/P17_decision.md) · [P27](../../P27_pretrain_transfer/reports/P27_decision.md) · [P28](../../P28_fudge_mbr/reports/P28_P27_C0_readout_reaudit.md) · [P30 生成](../../P30_constrained_curriculum/reports/P30_constrained_decoding_comparison.md) · [P30 多样性](../../P30_constrained_curriculum/reports/P30_diversity_analysis.md) · [P33](../../P33_exact_speculative_decoding/reports/P33_distribution_equivalence.md) · [P35](../../P35_factorized_structured_head/reports/P35_decision.md)
