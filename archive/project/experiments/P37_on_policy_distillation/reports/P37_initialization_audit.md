# P37 初始化与历史审计

【已直接核查】使用冻结 P17 M1 形成能模型（MatterGPT v4.0.2），8 层/条件流，512 隐藏维，183 词无偏置平坦 LM Head，形成能与晶系分别作为两条条件流。沿用 ASCII 空格分词、415 窗口、冻结 P28 首 EOS 和 P33 KV Cache。Seed 42 从历史 H0 权重加载两份独立参数，Teacher 固定 eval，学生对照同初始化。历史 P36 更新权重不参与。本阶段统一关闭 dropout，使生成和训练前向的原生概率可以复算。Seed 43/44 已核验 checkpoint 身份。配置、完整 tokenizer IDs、C2/读出/KV SHA 已锁定。[模型和数据锁](../data/model_and_data_lock.json) · [设计](../config/design.json)

| Seed | SHA256 | 用途 |
| --- | --- | --- |
| 42 | ec952a4de9e207b4686e3ae16f195243f64dc3b0f88ebe1108aa63aaa8f5230e | Pilot Teacher 和独立 Student |
| 43 | 43e7c0daa1d9f098e19597cab46c56f4c5135d38f48c5c014e047854804cb088 | 身份核验 |
| 44 | abffc692e4a4227592e865bc9ef45b7fb8652391da30b4a4c100dbd635c532d1 | 身份核验 |

P26/P27 冻结数据为 1847 Train、238 Val、238 Test 晶体组，无交集。K4 只使用 P36 已锁定的 84 个 Train 条件，K2/K3 复用通过留出隔离的 D2/D3 数据，各自从 M1 重新训练。在线完整请求约化组成若与 Val/Test 重合便整条隔离。Test 只用作身份隔离，不消费标签。Pilot 以 32 个独立验证条件组、每组四个相同请求槽评测。冻结规范要求三 Seed 与更大队列才支持稳定性结论。[条件队列](../data/train_conditions.json) · [评测队列](../data/eval_requests.json) · [样本量规范](../../../reports/generation_evaluation_sample_size_and_power_20261123.md)

历史 P36 单 Seed 仅在固定前缀上非法质量下降，C0 首犯从 48/96 至 51/96，结构产出和属性护栏未获放行。这个现象支持检查轨迹分布偏移，只凭历史数据不能确认它是主要根因。P28 的旧 C0 EOS 读出问题和 P30 多样性、流水线口径分别单列。[P36 总览](../../P36_constrained_decoding_distillation/README.md) · [P36 判定](../../P36_constrained_decoding_distillation/reports/P36_decision.md) · [P36 全臂表](../../P36_constrained_decoding_distillation/reports/P36_experiment_summary.csv) · [前缀迁移](../../P36_constrained_decoding_distillation/reports/P36_student_constraint_transfer.md) · [Soft KD](../../P36_constrained_decoding_distillation/reports/P36_soft_distillation_results.md) · [概率取证](../../P36_constrained_decoding_distillation/reports/P36_teacher_distribution_audit.md) · [Adaptive](../../P36_constrained_decoding_distillation/reports/P36_adaptive_kd_feasibility.md) · [P28 首 EOS](../../P28_fudge_mbr/reports/P28_P27_C0_readout_reaudit.md) · [P30 C2](../../P30_constrained_curriculum/reports/P30_constrained_decoding_comparison.md) · [P30 吞吐](../../P30_constrained_curriculum/reports/P30_parallel_throughput.md)
