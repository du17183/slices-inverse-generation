# P52 目标精度实现

T0 与 T1 共用对左移标签的逆序扫描，整数状态记录每种词最早出现的位置。当前位置为距离 0，候选须满足 0 ≤ d < 4096。不存在的词保留 −∞。对重复词只取首次位置。真实 EOS 照常保留，padding 及词表外 sentinel 不被当作候选。逐晶体处理，前缀不跨样本。

唯一训练干预是保存和传输 4096−d 的类型。T0 用 FP16，T1 用 FP32。Padding 继承该张量类型，两者有限掩码相同。沿用已封存的 P50 ListNet，收到张量后转 FP32，再做 Softmax、预测 LogSoftmax、求和及按有效位置取均值。全空目标行零权重。模型、TOP Head 和梯度仍走原 BF16 AMP 与 FP32 AdamW。无新温度、事件加权、K=2 损失或网络分支。

【已直接核查】P50 的作者 fork 在正式训练目标 kernel 中也写入 FP16。P50 为 SLICES 做了序列边界、有效位置分母及 PyTorch 后端适配。P52 不修改这些适配。首分并列是 FP16 数值行为，不能直接指称原论文方法有误。

[实现](../src/precision52.py) · [训练调用](../src/train52.py) · [P51 作者版本核对](../../P51_mtp_forensic_audit/reports/P51_TOP_implementation_difference.md) · [锁定源码、数据及权重哈希](../data/frozen_inputs.json)
