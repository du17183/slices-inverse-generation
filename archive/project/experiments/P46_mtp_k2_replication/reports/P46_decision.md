# P46 最终判定｜INCONCLUSIVE

【由数据推断】按预注册判定，算法原创等级为 A。

无预注册明确 STOP 项。

| 预注册放行项 | 结果 |
| --- | --- |
| C2 superiority vs M1 | PASS |
| C2 superiority vs M2 | PASS |
| C0 unique vs M1 noninferiority | 未过 |
| C0 novel vs M1 noninferiority | PASS |
| C2 novel vs M1 noninferiority | PASS |
| C0 unique vs M2 noninferiority | 未过 |
| C0 novel vs M2 noninferiority | PASS |
| C2 novel vs M2 noninferiority | PASS |
| C0 unique vs M0 noninferiority | 未过 |
| C0 novel vs M0 noninferiority | 未过 |
| C2 novel vs M0 noninferiority | 未过 |
| C2 vs frozen M0 | 未过 |
| C0 geometry | PASS |
| C0 proxy vs M1 | 未过 |
| C0 proxy vs M2 | 未过 |
| C2 geometry | PASS |
| C2 proxy vs M1 | 未过 |
| C2 proxy vs M2 | 未过 |
| C2 throughput panel | PASS |

| 最终问题 | 证据与范围 |
| --- | --- |
| 三 Seed 是否复现 | C2 相对 M1 的逐 Seed 差 8.40 [6.14, 10.54], 12.00 [9.33, 14.53], 8.60 [6.41, 10.81] pp。合并判定 INCONCLUSIVE。 |
| 相对同曝光 MLE | C2 Δ 9.67 [4.64, 14.69] pp。 |
| 相对参数匹配 MLE | C2 Δ 10.47 [5.96, 14.97] pp。 |
| 相对冻结 MatterGPT | C0 Δ 1.60 [-6.85, 10.05]，C2 Δ -1.87 [-6.35, 2.61] pp。 |
| C0 退化是否复现 | 相对 M1 合并 Δ -4.20 [-8.94, 0.54] pp。每 Seed 见主表。 |
| C2 增益是否稳定 | 对 M1/M2 跨 Seed 力度条件 [True, True]。 |
| 训练集外结构 | 相对 M1 的 C2 训练外 Δ 18.80 [15.82, 21.78]，相对 M0 Δ -8.67 [-16.21, -1.13] pp。 |
| 训练集记忆 | 相对 M0 的 C2 已见结构 Δ 6.80 [3.70, 9.90] pp，配合真实匹配/近邻看分布。 |
| 几何多样性 | 相对 M1 的 C0、C2 三 Seed 最低保留比分别 0.958 / 0.946。 |
| 形成能代理误差 | C2 vs M1 0.0598 [-0.0057, 0.1253]，vs M0 -0.1086 [-0.1980, -0.0192] eV/atom。 |
| 合理唯一结构吞吐 | 固定计时面板 C0/C2 相对于 M1 的吞吐比 0.971 / 1.099。 |
| 数据与计算效率 | M3T 近似等活跃 GPU 时间的 C0/C2 差分别 -5.27 [-11.67, 1.14] 与 8.80 [1.63, 15.97] pp。固定 token 曝光、辅助标签和 GPU·h 分开。 |
| 是否需 SLICES 专用机制 | 若目标是论文独立算法，需要独立机制和可证伪的新对照。 |
| 标准 MTP 能否独立创新 | A 级领域适配。B/C 均无本轮机制和实验支持。 |
| 是否转向 Mamba-2 | STOP 后优先进行短序列因果缓存与 H20 内核门。当前阶段仅有备选设计。 |
| 是否已获得第二点 | 目前没有。即使出现强端点证据，标准 K=2 仍是已有方法迁移。 |

[主要生成表](P46_generation_results.md) · [近邻与记忆](P46_novelty_and_memorization_analysis.md) · [备选方案](P46_backup_architecture_plan.md) · [原创性依据](P46_novelty_audit.md)。
