# 配置冻结与硬资源

compute-2，只运行物理 GPU0，UUID GPU-REDACTED。CUDA 内部映射为 0，GPU5 未启动 P60 CUDA 任务。用户允许共享且确有其他进程，作业通过独立 pid 和可用显存快照核验。全阶段串行占用预算 6 GPU·h，另固定 20 CPU worker。未终止其他任务。

宽度 256 / 深度 6 / 4 头，训练 seed 42，bf16 激活与 FP32 权重/loss，AdamW、梯度剪裁 1.0，batch 最多 64，梯度累积 1，100 步 warmup + cosine。预训练峰值学习率 .0004，微调 .00012，权重衰减 .02。30 次基准更新后封存 3,200 无标签 + 560 属性更新。所有权重均从适用验证损失选出，完整保存五个阶段里程碑。模型 ~5M 参数，不复制通用语言训练规模及作者 EMA。

[基准与显存](../metrics/benchmark.json) · [训练锁](../configs/train_frozen.json) · [设备快照](../logs/compute-2_preflight.txt)
