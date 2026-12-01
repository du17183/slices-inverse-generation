# P24 Selective LM 机制实现

原生 MatterGPT 使用已移位的序列标签。属性、晶系作为输入条件，模型首位置对应正文第一 token，条件本身不作为预测目标。原生 CE 包含首 EOS 之后复用 EOS ID 的 PAD。真实序列选择位置仅以首次 EOS 为界，以便独立监控一个生成 EOS 和重复的 PAD 标签。

实现 `L_i = CE(logits_i, target_i)`，S0 为所有合格 token 的平均，S1 固定生成器随机选取同数量，S2 用分离梯度的当前 CE 排序，S3 用 `L_i − reference_i` 排序。S1–S3 取合格位置中 `max(1, floor(kN))` 个位置，分母是实际选中数。稳定排序可重放同分时按位置取舍。参考缺失、形状不一致、有梯度或非有限参考损失立即拒绝。直接监督梯度在未选位置为零，因果上下文仍通过网络。 [实现](../src/training_objectives.py) · [CPU 单元测试](../logs/cpu_test_final.log) · [Rho-1 §2.2](https://arxiv.org/html/2404.07965v4)

合成测试验证四类数学目标中的选择机制、选择数、对照方向、可重复性及直接梯度。暂无真实 Excess Loss、元素/编号/周期边/EOS 选择率、损失或梯度结果。若后续有合格参考，需要利用解析器在固定样本上给位置标注类别，以原本合格 token 为分母报告选中与过滤率，并报告各类直接 logit 梯度和其分母。S4 暂无实验。
