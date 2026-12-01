# 检查点兼容

核查 101/102/103 × 5 臂 × 6 步的 90 条快照索引，其中 0 步是同一冻结推理主干。75 个非零快照逐个使用原始模型类或正确 K2 包装器 strict 装载，检查完整共享参数名和非浮点缓冲区。模型有 183 词、415 个输入位置、一个形成能条件、七个晶系系数输入、两路 Transformer 主干、融合线性层和独立输出头。每个来源的布局与部署模型完全匹配，额外 K2 头不会执行生成前向。验证的 C0/C2 仍使用 P28/P30 固定入口。

[兼容索引和词表](../manifests/input_lock.json) · [分组](../manifests/parameter_groups.json) · [全量 Checkpoint](../manifests/checkpoints.json) · [日志](../logs/inventory.log) · [端点等价](../metrics/benchmark.json)
