# P48｜历史方法去重及复用

【已直接核查】P46 的 K=2 使用同一官方 unembedding 和不同的因果预测路径。W0 来自 P46 Seed42 M1，W2 来自 P47 A3，W4 来自 P46 Seed42 M3。三个路径、模型摘要、训练计时、逐步曝光、起点及 schedule 摘要已记录。W2/W4 的联合目标保有相同的 `/2` 缩放。W0 保留单头基线。 [P46 架构](../../P46_mtp_k2_replication/src/arch46.py) · [P45 原损失](../../P45_advanced_sequence_architecture/src/mtp45.py) · [P47 低固定权重](../../P47_constraint_aware_mtp/src/weights47.py) · [P48 复用身份](../data/historical_audit.json)

P47 通过冻结参考模型的非法词元概率对 H2 逐位置重加权，并采用相同分布置换与语法阶段排除混杂。P48 的固定 λ、更新进度和共享梯度均无需计算该概率。与 P45 的 K=3 和事件对齐方案相比，P48 不改变预测范围、标签或头数量。 [P47 方法](../../P47_constraint_aware_mtp/reports/P47_ca_mtp_algorithm.md) · [P45 训练定义](../../P45_advanced_sequence_architecture/src/mtp45.py)

P44 完整事件去噪改变预训练任务。P48 两条候选均在更新中保留 H1 监督，严格使用相同原始序列。入口复用 P28 的首次 EOS、P30 C2 和 P46 结构评价。 [P44](../../P44_grammar_aware_event_denoising/) · [P47 推理入口](../../P47_constraint_aware_mtp/src/sample47.py) · [P48 推理适配](../src/sample48.py)

P46 的三 seed 证据只支持标准 MTP 的局部 C2 增益，整体判定保持 INCONCLUSIVE。P47 的 STOP 维持。 [三 seed 判定](../../P46_mtp_k2_replication/reports/P46_decision.md) · [单 seed CA-MTP 判定](../../P47_constraint_aware_mtp/reports/P47_decision.md)
