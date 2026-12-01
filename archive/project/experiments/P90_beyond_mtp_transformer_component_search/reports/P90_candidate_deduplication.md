# P90 历史去重与可行性

以 P14–P89 的只读索引、真实训练回执、检查点清单、正式面板与旧裁决为依据。实验历史复核到 P88。当前项目中尚未发现 P89 运行目录。[历史文件与 SHA](../manifests/P14_P89_history.json) · [P90 注册表](../configs/component_registry.tsv)

## 核查出的历史状态

| 阶段 | 实际训练与正式面板 | P90 处置 |
| --- | --- | --- |
| P85 | ResFormer、Canon-B、DenseFormer、GatedAttention 均有训练收据和 C2 每臂 500 请求。DenseFormer 的开发选择是 F0，正式结果是冻结权重。四项历史裁决为 STOP。 | 不重复实验。TalkingHeads 在单层跨头线性混合，和输出门、深度平均是不同操作。 |
| P86 | 除 MLE/K2 外 20 个训练臂收据齐全。C2 每物理快照 200 请求。DepthAttention、M3Former、DCA、mHC、HiRes、VWN、AttnRes、SATFormer、Differential、AdaMTP、两方向课程、FSP、MBF、DyT、xIELU、Engram、HyperConnections、MegaEMA、SquaredReLU 全部查到。 | 不重复。将训练完成、开发选择 F0 与实际选择训练后权重分开。mHC、HiRes、AttnRes、FSP、DyT 等正式 F0 不能用来声称训练后的架构有收益。 |
| P86/MuToR | P86 无独立训练回执。P50 R4/R5 是固定/随机未来步长 register；各有训练收据、步数检查点、C0/C2 各500请求，P51 又复核了 R5 和等钟快照。 | 记为已有正式结果。P50 的 STOP 与 P51 的等钟局部新颖性信号同时保留，形成能护栏未闭合。 |
| P87 | 8701/8702/8703 各六个训练臂，主要正式 C2 每逻辑臂每 Seed 500；SATFormer 和 MegaEMA STOP，AdaMTP 和逆向课程 CONDITIONAL GO。 | 不重训。单层 CoPE、QK-Norm、共享深度与 P87 value 注入或 EMA 的计算对象不同。 |
| P88 | 8801 七个训练臂、每主臂 300 条；固定覆盖进入三 Seed 复验候选，熵选位和试过的结构前缀变体未过有关门。 | P89 独立保留，P90 无 FixedCoverage 或重跑逆向课程。对比 Standard K2 只作固定监督控制。 |

[P85 源码](../../P85_transformer_architecture_benchmark/src/architecture85.py) · [P85 裁决](../../P85_transformer_architecture_benchmark/reports/P85_final_decision.md) · [P86 训练](../../P86_large_scale_transformer_innovation_search/reports/P86_implementation_status.md) · [P86 代码](../../P86_large_scale_transformer_innovation_search/src/architecture86.py) · [P86 结果](../../P86_large_scale_transformer_innovation_search/reports/P86_final_decision.md) · [P50 实训](../../P50_mtp_future_supervision_research/reports/P50_final_decision.md) · [P51 复核](../../P51_mtp_forensic_audit/reports/P51_MuToR_R5_clock_reaudit.md) · [P87 裁决](../../P87_positive_transformer_candidate_replication/reports/P87_final_decision.md) · [P88 裁决](../../P88_adamtp_structure_aware_mechanism/reports/P88_final_decision.md)

## 本轮 19 个候选及额外技术评估

前 19 项逐臂源码逻辑、初始化差、测试和训练状态见注册表与独立 CPU 回执。下面未启动的配置给出技术理由。结合六个家族筛选的总数为 32 个配置。

| 家族 | 技术评估但未启动 | 判据和技术原因 |
| --- | --- | --- |
| Attention | GQA-4 | 从 8 个 KV 头减为 4 个。对受影响层 KV 字节理论减半，Q 头保持 8。对预训练 K/V 做均值不是等价变换。在当前约 415 token 请求上没有预先证实 KV 为主瓶颈。 |
| Attention | MQA-1 | KV 比例 1/8，Q 和全注意力位置矩阵仍在。共享更激进且无函数等价证据。 |
| Attention | MLA 低秩潜变量 | 需要共同潜变量和重构投影，缓存内容和输出误差都需要重做，压缩路径缺少统一部署计时。 |
| FFN/MoE | Expert Choice | 用未来位置的分数决定当前 token 是否进入专家，整序列计算与增量不一致。原版按该因果门拒绝。 |
| FFN/MoE | SoftMoE | 整序列 slot 在当前 token 的输入已混入未来信息。因果前缀 slots 是另一个新算法。 |
| FFN/MoE | 结构角色路由 | 先观察不加角色的路由使用。至少先验证前缀可见角色特征、相同角色匹配的置换对照及三 Seed 的稳定专家分工。 |
| Normalization/Residual | 原版 DeepNorm | 替换残差和归一化点、按深度改变初始化。直接写回预训练权重会改其函数，当前每分支仅 8 层。 |
| Normalization/Residual | 原版 ReZero | 预训练支路全部置零会擦除已学习函数。零初始化新增路径与 P85/P86 既有迁移手段重叠。 |
| Position | T5 可训练分桶 | 零偏置可等价迁移，但此预算下与 FIRE/ALiBi 在按距离干预方面重叠。保留绝对位置作为共同初始路径。 |
| Position | 原生 NoPE | 删除已有位置表会改变全部层输入。需要另训无位置权重对照。 |
| Dynamic Depth | 正文训练 MoD | 原论文静态 top-k 容量的选择依赖序列级竞争，单独因果采样路由必须证实。实际训练的是 prefix-only threshold 版本。 |
| Dynamic Depth | CALM / ACT | CALM 的缓存代用和 ACT 的训练/推理预算各自需要保证。当前执行固定迭代 RecurrentDepth，对照动态阈值路径。 |
| Embedding/Output | Adaptive Softmax | 词表只有 183，输出表只有 93,696 参数。改写归一化与稀有词不一定值得。先由部分绑定与 SVD 分别检验。 |

上述选择基于预训练兼容、严格因果和有限上下文，保留文献原算法及本地适配差异。未运行的配置没有生成效应结论。[文献证据](P90_literature_catalog.md) · [阶段协议](P90_protocol.md)
