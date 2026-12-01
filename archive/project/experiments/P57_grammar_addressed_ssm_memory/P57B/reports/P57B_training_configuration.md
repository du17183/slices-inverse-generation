# K2 与固定数据

P46 代码复用标准 AdamW（lr 1e−4，β 0.9/0.95，张量矩阵 decay .1，梯度范数裁剪1.0），BF16 autocast 与 FP32 SSD 状态。有效 batch32，无额外累积。标准损失实码为 (CE_next＋CE_future)/2，两项按各自有效标签归一化。目标提取保持 P46 的 K=2 PAD/EOS 行为和官方词表 Head。A2 不用真实 V 计算内容分数。每个正式臂从相同状态重启，训练种子42，固定同一新请求集和晶系组（不同于训练 Seed 的统计单位）。

| 拆分或属性 | 记录 |
| --- | --- |
| A_train | 1847 |
| A_val | 238 |
| 固定条件组 | 50 |
| 固定 Sampling Batch | 25 |
| 请求量 | 500 |
| 目标 | −1.0 eV/atom |

[锁定配置](../config/locked.json) · [请求](../data/requests.json) · [P46 目标源码](../../../P45_advanced_sequence_architecture/src/mtp45.py)
