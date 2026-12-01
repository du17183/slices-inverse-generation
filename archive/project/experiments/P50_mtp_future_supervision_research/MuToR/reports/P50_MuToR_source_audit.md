# MuToR 作者代码

论文为 Gerontopoulos、Gidaris、Komodakis 的 NeurIPS 2025 工作。官方语言分支固定于 `9b33d632cc8b2ae43ac0e1addab6fed7f21c7cc4`。发布训练脚本支持 Gemma 2B 和 Llama 3 8B，模型权重由作者 Hugging Face 链接发布；此次复用固定 MatterGPT 初值。官方 requirements 固定 Transformers 4.43.0。作者 `finetune.py:355–369` 扩词表并由模型 initializer 初始化新输入行，Gemma 使用高斯初始化。移植只增加一个 std=0.02 的训练向量，不改已有词表和 H1。

`finetune.py:172–307` 在回答每个真实 token 前插入 register，等价于在上一个可见 token 后插入；每次预处理 draw 一个均匀整数 k=d−1。真实 token 不看任何 register，register 可看因果真实前缀和自己的值。注册 token 共用输入向量，真实与 register 对同一 LM head 求 logits；`gemma_mutor.py:273–293,1136–1169` 核对位置和两项逐 token CE；`finetune.py:498–511` 用 `(1−a)L1+aLreg`，`scripts/bash_0.sh` 默认 a=.3、d=1…4。训练仓库只处理 B=1 的语言样本，论文/脚本均未将固定 d=2 配置报告为对照结果；R4 是本任务匹配 K=2 的消融。R5 保持作者的偏移范围，并按当前有效批次抽一次。

推理源码 `src/eval/evaluate_gsm8k.py:90–117,161–163` 调用去掉 register 的模型。文章的语言 Table 3 在 Gemma 2B 的 GSM8K 任务报告 dmax=4 时 42.10%，Next-Token 38.87%，另有图像和星图证据。这些指标只用于确认方法来源。

[论文 §3](https://arxiv.org/html/2505.10518v1#S3) · [作者训练代码](https://github.com/nasosger/MuToR/tree/9b33d632cc8b2ae43ac0e1addab6fed7f21c7cc4) · [作者检查点索引](https://huggingface.co/nasos10/models) · [固定 Transformers 实现](https://github.com/huggingface/transformers/blob/v4.43.0/src/transformers/modeling_utils.py)
