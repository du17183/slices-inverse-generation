# P49｜架构与继承权重

完整严格读取 P17 MatterGPT H1 的 51,370,496 参数。输入 embedding、类型与位置 embedding、形成能/晶系条件、双路 Transformer、融合、最后归一与词表投影继承。真实 183 词表、415 位置与 P46 同源。新增一层 MatterGPT 自带因果 Transformer Block、双输入 RMSNorm、512×1024 无 bias 投影及输出 RMSNorm。两臂所共享的辅助结构初始化逐值同一，Block 的两个残差输出起点沿用 P45 的零初始化。

M3 共 55,048,704 个参数，新增 3,678,208。M4 共 55,049,216，唯一新增差异为 512 个未来位置常量参数。两臂使用同样形状的层、投影及标签。共享词元表和输出头分别在主辅路径复用，输入表与输出头仍是原模型各自的权重。M3 多一条从 H2 到共享词元表的查表梯度路径。训练 FLOPs 用 P46 近似另加投影 `12 × batch × padded_length × 512²`，不含 RMSNorm 等低阶项。推理调用 `deployment()` 后只使用原模型。

[源码](../src/sequential49.py) · [参数与梯度实测](../data/causal_contract.json) · [继承身份](../data/identity_lock.json)
