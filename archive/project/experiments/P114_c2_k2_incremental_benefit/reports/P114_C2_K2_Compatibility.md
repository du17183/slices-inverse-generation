# P114 C2 与 Parallel K2 兼容性

**兼容。** P93 单独 K2 的 t+1、t+2 使用共享 Transformer 状态 (h_t) 和共享 183 词表投影 (W)。主头对应 (Wh_t)，辅助由额外因果 block (B(h_{\leq t})_t) 变换后经 (W) 输出。单独 MLE 的部署接口与 K2 主头一致。P113 明确将 `model.base` 交给 B2，缓存路径末端调用 `base.head`。K2 辅助 block 只在训练及独立 teacher 诊断中调用，C2 在推理时取得主头 logits。[原 K2/MLE 前向](../../P45_advanced_sequence_architecture/src/mtp45.py#L63) · [P93 模型选择](../../P93_pra_k2_synergy_validation/src/combination.py) · [P113 生成入口](../../P113_pra_k2_d4_triple_combination/src/generate113.py) · [B2 主头](../../P107_c2_aware_active_row_scheduling/src/kv_cache_compaction.py#L61)。

### C2 状态和终止

- 状态由头部语法、已声明节点数、边阶段、待配对端点与覆盖位集确定。端点只能指向当前已声明的节点，并且受剩余 token 预算检验。补齐未覆盖节点 (m) 的整边成本下界为 (3\lceil m/2ceil)。首端、次端、周期 image 阶段分别计入剩余半边成本及新覆盖。这是语法和节点覆盖预算，双向连通、几何可实现性和三维重构由后续检查处理。[B2 掩码](../../P30_constrained_curriculum/src/mask30.py#L32) · [底层图状态](../../../p15_20261122/src/constraints.py#L72)。
- B2 在每一步应用当前 C2 掩码，再以温度 0.9、top-k 50、top-p 0.9 取下一个 token。EOS 只在边界且全节点都已覆盖时允许。空支持时的哨兵与自然 EOS 独立计数。415 的窗口上限可使已闭合前缀在无显式 EOS 时终止。正式数据 9,953 条合规自然结束、31 条到上限，0 个空支持哨兵、0 个非法端点、0 个违规 EOS。样本在窗口上限可以闭合到合法前缀，仍按 P113 规则记为未完成输出。[B2 截断和 EOS](../../P108_b2_grouped_prefix_drift/inference/scheduler_interface.py#L118) · [逐步 Replay](../src/replay114.py)。
- 若未来使用多 token 部署，第二个 token 的合法集必须用实际接受第一个 token 后的状态重新计算。保存的 H2 诊断只在真实中间词之后检查合法性，无法代替部署合约。[冻结诊断](../data/teacher_c2_replay_diagnostic.csv)。

### 训练标签、损失和共享梯度

P93 的实际目标为 `0.5*CE(t+1)+0.5*CE(t+2)`，每头按各自非 padding 标签计均值，`ignore_index=-100`。t+2 从 t+1 标签移一位；真实 EOS 是合法标签，EOS 之后的填充无监督。复算三个 seed 各 64,000 例曝光的 tape、t+1/t+2 packed mask 和全部 12 张训练更新日志。20,000 条不同训练例按原语法逐 token 回放全部通过。因此在固定数据上，未发现时间错位、越样本边界或有效期后 padding 监督。2,000 次更新中的实际主辅平均与日志一致。[标签构造](../../P45_advanced_sequence_architecture/src/data45.py#L47) · [CE 和权重](../../P45_advanced_sequence_architecture/src/mtp45.py#L85) · [本轮掩码审计](../data/train_label_audit.json)。

主干与输出投影收到两项梯度，辅助 block 只收到辅助损失。P93 保存合成后训练梯度和特定权重范数，无法从记录恢复每批主辅梯度夹角。P48 的另一批 SLICES K2 探针中，标准权重初始化有 23/32 批共享梯度内积为负，500、1000、2000 步整批探针未见负内积。该现象属于 P48 的批与快照，P93 的实际冲突频率未知。[P93 更新日志语义](../../P93_pra_k2_synergy_validation/src/train93.py#L93) · [P48 梯度实测](../../P48_mtp_auxiliary_task_optimization/reports/P48_gradient_conflict_diagnostics.md)。
