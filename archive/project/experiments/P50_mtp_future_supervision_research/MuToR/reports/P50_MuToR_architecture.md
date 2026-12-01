# MuToR 在 MatterGPT 的布局

正常 query x_t 只可见满足 j≤t 的普通 token 和条件槽；register r_t 只可见相同普通前缀和自己的 key/value。每层都严格屏蔽 regular→register 和跨 register。把物理槽位排列为 [条件,普通,register]，按排列同构重现作者的交替布局。作者位置规则是 r_t 取原始序列的 t+d−1。这里使用预训练的绝对位置表，目标为 y[t+d−1]（y 已左移），越界或 padding 目标忽略；普通 token 原位置和双条件前缀不动。Register aux 重用两个 MatterGPT trunk、融合层及原来的 H1；没有增加 K=2 专用 block。总共新增 512 参数。未把训练专用 <reg> 加给 SLICES tokenizer，原版扩大输出投影的额外 register 类不出现在这里的交叉熵分母。

R4 固定 d=2；R5 均匀抽 d∈{1,2,3,4}。每批使用 NumPy seed 45042 的独立流，主损失和辅助损失各按真实标签数作平均。去掉 register 在相同权重的原生 H1 里无需新 token、额外 head 或 forward。跨 dropout 训练调用不要求随机流位级相同，关闭 dropout 的 CPU 协议用数值容差核对原生 H1；推理实际直接使用保存的原生模型。

该端口扩展的是训练序列，布尔掩码限制可见性但稠密 SDPA 仍可能计算屏蔽位置。统计实测活跃耗时、大小和峰值，以及按有效可见边的 FLOP 估计。主报告不能将逻辑 FLOP 当作硬件计数。
