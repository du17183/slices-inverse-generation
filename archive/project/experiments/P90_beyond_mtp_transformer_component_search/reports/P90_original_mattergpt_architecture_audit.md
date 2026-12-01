# 冻结 MatterGPT 架构

严格加载 P17 起始权重，共 **51,370,496** 参数。两个独立的八层解码流分别用形成能与七维晶系条件作第一个位置，共享 512 维 token / 绝对位置 / 类型嵌入，最后拼接后做 1024→512 融合、LayerNorm 和 183 类无偏置输出。输出与输入矩阵地址不同，无权重绑定。官方 415 个结构位置加条件共 416 个缓存位置，两个流均执行全深度。源文件 SHA256 `706e9651c0bf704d001d508593deec5cb0b85416605f2553738e3bf7745464cc`，仓库 HEAD `94ef8e079b69c37138159805e3c701b8df87a5d7`。源文件 [MatterGPT](../../../repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/model.py)，前向和 Block 在 158–187、268 行起。若为仓库有工作树补丁，以该文件实际 SHA 为准。

- Attention 为 8 头×64，Q/K/V 与输出各有独立偏置线性投影。当前实际 PyTorch 因果 SDPA、点积分数除 √64、softmax、attention dropout 0.1、输出 dropout 0.1。快速 SDPA 与已有增量缓存为成熟工程路径。没有 Head 混合、QK-Norm、GQA/MQA、RoPE 或相对偏置。
- FFN 是 512→2048→512、GELU、输出 dropout 0.1，4 倍扩张，无 GLU 与专家。每块 FFN 线性代价约 4,194,304 FLOPs/位置，本项参数 **33,595,392**，占 **65.40%**。
- Pre-LN、终端 LN，ε=1e-05。残差为普通 x+F(x)，无 LayerScale 或动态跳层。原预训练绝对位置表是权重的一部分。更换需明确测初始差异。
- 词表只有 183，分层 softmax 的潜在省量有限。D20000 各 token 频数与八条冻结序列 CPU 激活/梯度 RMS 保存在审计 JSON。训练实际 FLOPs 不从理论代价冒充。

[参数与计算表](P90_parameter_and_compute_breakdown.csv) · [激活、梯度、频数](../manifests/base_architecture_audit.json)。
