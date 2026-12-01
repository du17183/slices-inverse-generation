# P35 与 P19 的机制去重

P19 保持原生 \(z=Wh_t\)，训练目标为全词表 CE 加端点加权项及合法集合 CE。对于 \(y\in C\)，\(CE_C=\log\sum_{i\in C}\exp z_i-z_y\)。因此合法集合内 CE 可降低，而真值的全词表 NLL 仍增大。按划分、Group ID 和位置逐项核对角色、真值 ID、候选位图，171,942 个共有端点全部一致。P19 另有 3,970 个端点在本轮 P27 清单交集外。[P19 损失](../../P19_legal_endpoint_loss/src/objectives.py#L29) · [交集证据](../data/contract_receipt.json)

P35 H1 用固定编号行，H2/H3 的各节点分数直接依赖相应声明位置的隐藏表示。V 输入已提交 U 的 key，H3 周期分类输入两个端点 keys。P35 用相同真实词 CE，重参数化守恒当前角色候选集合的概率质量。合法集合内改进无法靠扩大集合总质量得到。节点 key 互换实验让 H3 的相应 U 分数互换，H1 输出逐位相同。[实现](../src/heads35.py) · [因果检查](P35_p19_ablation_and_causality.md)

P19 确认比较 L2−L1 的合法 Top‑1 为 −0.00841 pp，95% CI [−0.07867, +0.05984]，端点全词表 CE 增加 0.002478 nat。L2−L0 的合法 CE 改善 0.001515 nat。P19 使用联合任务 M1 seed 42、两组各 256 个训练组和两确认组，训练含 EOS/PAD。本轮用三个形成能 M1、512 个训练组和 238 个验证组，保留首个 EOS。权重、任务和训练口径不同，历史结果独立陈列。这些证据不足以归因 P19 的失败根因。[P19 确认结果](../../P19_legal_endpoint_loss/reports/P19_decision.md) · [P19 训练与分组](../../P19_legal_endpoint_loss/reports/P19_frozen_backbone_pilot.md)

