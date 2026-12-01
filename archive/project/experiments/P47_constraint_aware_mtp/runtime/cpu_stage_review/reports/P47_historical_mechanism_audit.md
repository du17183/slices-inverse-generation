# P47 历史机制与权重审计

【已直接核查】用 P46 完整清单、完成回执和逐项来源锁核对 A1/A2。P46 的 Seed42 M1、M3 从同一 P17 M1 起点训练 2,000 步，固定 32 条/批，H1 9,266,069 个位置，M3 H2 9,202,069 个位置；P45 K=2 两项按有效位置分别取均值并等权相加后乘 1/2。AdamW fused、BF16 autocast / FP32 权重、lr=1e−4、clip=1、矩阵 decay=.1、零 warmup。A1/A2 复用权重，使用 P47 独立随机流重新生成。C0 与 C2 维持两个分母。

P46 K=2 相对 M1 的 C2 +9.67 pp [4.64,14.69]、C0 −4.20 pp。三 Seed C2 训练外计数 M1 923、M3 1,205、冻结 M0 1,335。P46 给 INCONCLUSIVE。复用原本的 D2 各构件作为保护对照。完整 P46 [判定](../../P46_mtp_k2_replication/reports/P46_decision.md) · [权重源锁](../data/source_lock.json)。

| 历史 | 输入与实际作用 | P47 的独立差异与可检验对照 |
|---|---|---|
| P18 Graph Bias | PrefixGraph 读已见端点和周期偏移，改变 attention bias。冻结主干 CPU 跨目标无放行。 | 训练前静态前缀评分，只调整 H2 的样本权重，主干架构及推理路由沿用原版。[源码](../../P18_graph_attention_cpu/src/prefix_graph.py) · [旧判定](../../P18_graph_attention_cpu/reports/P18_decision.md) |
| P19 Legal-set 与普通端点加权 | 对当前 U/V 的合法条件概率直接优化，比较静态端点权重。冻结头结果未过门。 | 当前合法集合的冻结质量不进入梯度，作用目标是仍在全词表上的 t+2 CE。[源码](../../P19_legal_endpoint_loss/src/head_pilot.py) · [旧判定](../../P19_legal_endpoint_loss/reports/P19_decision.md) |
| P25 LESS 与 Unlikelihood | 按样本梯度影响选数据，另用已认证负 token 惩罚概率；两个路线都未取得最终收益。 | 同全部数据、无增删监督标签，未用梯度挑数据或修改训练序列。A4 匹配预先可见的普通预测难度近似。[源码](../../P25_data_selection_unlikelihood/src/train_ul25.py) · [旧判定](../../P25_data_selection_unlikelihood/reports/P25_decision.md) |
| P30 / P38 C2 | P30 在推理 mask token；P38 审计实际移除概率质量及几何响应，涉及推理干预。 | P47 将相同可核查语义转为冻结教师训练协变量，运行 C0/C2 时均无新增控制。r 的观测本身已有明确先例。[P30 mask](../../P30_constrained_curriculum/src/mask30.py) · [P38 审计](../../P38_token_level_diversity_attribution/reports/P38_decision.md) |
| P41 coarse plan | 由组成/晶系等预测节点数和边密度，以计划对生成 logits 做偏置。 | 不用将来实际节点/边数，没有规划器，观察当前声明和覆盖而且只让 r 影响辅助训练。[源码](../../P41_coarse_to_fine_generation/src/plan_decode41.py) · [旧判定](../../P41_coarse_to_fine_generation/reports/P41_decision.md) |
| P44 D3 | 隐去完整事件为去噪恢复任务，训练输入上下文改变。 | P47 保持真实因果前缀和标准 t+2 标签，不做恢复。[旧目标](../../P44_grammar_aware_event_denoising/reports/P44_denoising_objective_audit.md) |
| P45 EA1 | 交换 H2/H3 的真实未来事件标签，C2 下降后 STOP。 | 不交换标签、不增加 H3、不读未来事件类型。A5 专门排除只按当前语法阶段固定加权。[EA1](../../P45_advanced_sequence_architecture/reports/P45_event_aligned_mtp_design.md) |

普通预测难度是直接竞争解释。A3 排除整体减弱，A4 匹配权重分布和阶段、长度、因果熵，A5 排除阶段均值。只有相对三者有预注册生成增量才支持 P47 的机制。
