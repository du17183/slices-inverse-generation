# TOP 目标存档格式

每个 NPZ 的矩阵形状为（真实标签位置数，词表 183）。sequence_starts 记录每条晶体的展平起止索引，groups 与词表列身份一同保存。labels 是左移后的下一真标签 ID。roles 顺序为 HEADER、NODE、U、V、PERIOD、EOS。first_distance 相对左移标签，缺席项是 −1。

- v0_fp16 原样调用 P50 FP16 标签构造。
- v1_fp32 由独立整数距离直接生成 4096−d，缺席项 −∞。
- v2_log_probability 从 −d 归一化，取自然指数得到概率。与 V1 的 softmax 相等至 FP32 数值精度；缺席项质量为 0。

两个存档完整覆盖 A_train 和 A_val，只保存标签及目标。
