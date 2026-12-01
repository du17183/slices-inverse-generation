# TOP FP16 数值精度复核

**【已直接核查】V0 精确复现 251,575/267,455 个训练首分并列（94.0626%），这些并列全部由 FP16 写入量化产生。** 验证独立重建为 31,949/34,152。相同窗口的 V1 FP32 和 V2 均得到每个真实位置唯一的最高分。

- 从 P43 封存 Token ID 和 A_train/A_val 清单重新计算整数首次出现距离。真 EOS 保留，越界/填充不成为候选。按序列隔离，没有跨晶体读取。对所有真实位置验证独立距离逻辑的 FP16 投影与 P50 历史函数逐元素相等。
- V1 以 FP32 存 4096−d 后稳定归一化。V2 先在整数域消除公共偏移，计算 −d 的 logsumexp，再存 log p。两者实际最大概率差为 1.19e-07。V2 的缺席项为 −∞，实际空目标行的权重全零。
- 13 项合成数值边界验证覆盖短窗/长窗、重复词、未知词表 ID、padding、空目标及极大公共偏移。W=2²⁵ 的 V1 已可能连一位整数差也丢失，V2 在该测试保留顺序。FP32 log-softmax、ListNet 和空行零梯度另用确定性数值测试通过，位于 [测试回执](../data/listnet_numeric_test.json)。这些数值来自测试输入。
- **【无法核查】P50 实际排序头 logits、模型 ListNet 的 V0/V1 差、梯度方向/范数/异常比例。** 检索 P50 完整 SHA 清单、T4 运行目录、逐请求 `raw.json`、训练和验证写出路径 `train50.py`、`sample47.py`。保留了 loss/rank/top-k 聚合和生成 ID，缺失逐位置 TOP logits。P51 没有生成新的模型输出。对任意同一组 logits，预测侧 ∂L/∂z 的差可以解析写成 p₀−p₁（每个有效位置、未除以平均分母），实际网络梯度还依赖对应 Jacobian。
- **【由数据推断】** 量化使目标信息明显改变；已有训练/生成结果仍不足以判定这是否是 TOP 失败的原因。P50 的 STOP 保持。

[训练 NPZ](../data/TOP_A_train_targets.npz) · [验证 NPZ](../data/TOP_A_val_targets.npz) · [输入 SHA](../data/inputs_top.csv) · [V0/V1/V2 数据说明](../data/TOP_target_archive.md)
