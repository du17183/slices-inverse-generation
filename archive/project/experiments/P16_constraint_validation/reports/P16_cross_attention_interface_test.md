# Cross-Attention 的 CPU 接口与因果检查

**PASS，进入训练设计与预注册。** 独立模块通过原权重加载、关闭等价、因果和梯度检查。未进行参数更新或正式训练。

接口把每个属性标量和属性 ID 变成单独的 memory token，用晶系向量形成独立有效 token。原 MatterGPT 的双因果流走到融合隐状态，以其当前时间位置做 query。Key 和 Value 均只读取条件 memory。标量 gate 取 sigmoid，融合为 h′ₜ = hₜ + σ(Wᵍhₜ+bᵍ)·MHA(LN(hₜ), M, M; mask)。复用原 LM head。没有输入未来 SLICES 的接口。关闭分支直接调用未改动的原 forward。

| 检查 | 实测 |
| --- | --- |
| Memory / Q | [2, 3, 16] / [2, 13, 16]（含原生首个条件位置） |
| Padding mask 改值最大偏差 | 0.0 |
| Gate 范围 | 0.332367–0.634487 |
| 梯度范围 | 0.000528563–0.00693497，均有限且非零，padding 梯度为零 |
| 真实权重 strict load | baseline_joint_seed42 |
| 关闭最大差，桩／真实 | 0.0 / 0.0 |
| 前 7 位置最大因果差，桩／真实 | 0.0 / 0.0 |
| 扰动未来、生效输出及条件响应 | 未来输出发生变化，改变活动属性也改变输出 |

原 checkpoint 用真实 CPU 模型完成短序列推理等价性，改变未来 token 时前七位置的 logits 保持一致。另在 toy 尺寸反向检查条件、投影和 gate 梯度，没有优化步骤。当前 adapter 的 padding 只作用于新 memory，原生分支仍使用同一份完整有限条件。

正式实验需冻结训练数据、额外参数量、更新预算、入口种子与目标干预。至少设原始条件注入、参数量对齐的标准 Cross-Attention、候选专门机制，各自 C0/C2。此处验证接口可行性，标准 Cross-Attention 本身与属性单调性都未作创新或收益判定。

[独立模块](../src/cross_attention.py) · [测试](../src/test_cross_attention.py) · [原始数值](../data/cross_attention_cpu.json)
