# P60 与历史机制

- 【已直接核查】P30 C0/C2 的合理唯一结构为 83/300 与 246/300；几何复合距离为 0.4512→0.3508（77.7%）。C2 保持为强产出基线。P30 的多样性门未过，历史分母不能直接用于 P60。
- 【已直接核查】P20 等价视图对比、P27 自监督到因果生成、P43 事件表示和 P44 完整事件因果去噪预训练均已实查。P44 三臂恢复门与下游因果生成表现分离；C2 的合理唯一为 103、101、104 / 128。P60 在独立双向网络上训练吸收扩散，用 reverse 过程真正修改历史已生成的结构；输入可以同时看到遮蔽区两侧。
- 【已直接核查】P31 DPP、P32 DBS、P34 MAP-Elites 包含选池或搜索，P39 EOS 续写是末端探索。B1/B2 对照分别覆盖简单重抽和保前缀重续写。P54 图关系是因果预测，P46 标准 K=2 只作为相同 AR 起点，P57 记忆和 P58 预算分配未重训。
- 【已直接核查】P59 的 STOP 属于固定周期图的连续几何流。本 P60 按新委托改做离散图编辑，被遮蔽事件允许换边。无需参考 CIF 原子映射和几何流训练。

[旧 P30 判定](../../P30_constrained_curriculum/reports/P30_decision.md) · [P43 事件证据](../../P43_structured_sequence_research/reports/P43_event_representation_audit.md) · [P44 结果](../../P44_grammar_aware_event_denoising/reports/P44_decision.md) · [P39 对照](../../P39_eos_boundary_branching/reports/P39_decision.md) · [P59 判定](../../P59_flowllm_crystalflow_adaptation/reports/P59_decision.md)
