# P48｜主任务优先梯度投影

两头的共享参数上设 \(d=g_1^\top g_2\)，更新梯度为 \(\tfrac12[g_1+\lambda(g_2-\min(0,d)g_1/\max(\|g_1\|^2,10^{-30}))]\)。H1 与 H2 的独占梯度分别保留 \(g_1/2\) 与 \(\lambda g_2/2\)。只做全局投影，只启用一个投影候选。Gate 控制整个共享的辅助梯度，Norm 保持原辅助方向并匹配投影后范数。两者均保留独占梯度路径。

使用 FP32 参数与梯度计算，BF16 autocast 前向，训练以实际 batch32 累积一次为单位。若外部引入微批累积，要求按有效标签计数归约出两任务的完整批梯度后投影一次。剪裁位于合成后，随后 AdamW；当前 BF16 无 GradScaler。原始空间内积仅是一阶解释。诊断在独立目标批上同时记录实际 AdamW 位移的主梯度内积和后验损失。 [数学实现与对照](../src/objectives48.py) · [CPU 测试](../logs/test_objectives48.log) · [AdamW 工程诊断](../src/diagnostics48.py)

GP 只有满足冻结诊断门才进入生成 Pilot。实际成本和等活跃时间终点随该门结果登记。投影机制的论文措辞见文献去重。 [分析合同](P48_preregistered_analysis.md) · [文献审计](P48_literature_and_source_audit.md)
