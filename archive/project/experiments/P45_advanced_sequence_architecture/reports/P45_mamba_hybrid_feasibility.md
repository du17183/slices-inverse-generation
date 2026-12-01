# P45｜Transformer–SSM 混合架构

- Mamba 1 的输入相关选择性状态空间控制状态传输和读出，选择性 scan 的实现决定吞吐。Mamba-2 的 SSD 推导将某类 SSM 关联到结构化注意力，分块利于矩阵计算。Mamba-3 进一步调整离散化、状态表达和 MIMO 路径，目标含推理效率。Jamba 为 Mamba/Attention 混合并使用 MoE，不能把它的总体效率归因于交叉放置。Falcon-H1 并行混合两类通道，也不等同于交替替换单层。[Mamba 1](https://arxiv.org/abs/2312.00752) · [SSD](https://proceedings.mlr.press/v235/dao24a.html) · [Mamba-3](https://arxiv.org/abs/2603.15569) · [维护中的官方源码](https://github.com/state-spaces/mamba) · [Jamba](https://arxiv.org/abs/2403.19887) · [Falcon-H1](https://arxiv.org/abs/2507.22448)。
- 【已直接核查】A 2,085 个结构真实前缀长度 P10/P50/P90 为 68/128/253，最高 415 以内。把这些长度逐档代入状态形状，单个 512 维 attention 层 BF16 K/V 为 138/258/508 KiB/样本；选 d_inner=1,024、d_state=128 的 SSM 示意状态为 256 KiB/层/样本，另带卷积缓存、部分实现还需更高精度。P10 下此 SSM 可反而更大，P50 基本持平。迁移的批 padding 通常接近每批最高长度。上式只是缓存帐与缩放形状，不是已跑 Mamba 的时延，不能从长文实验直接外推。原 Transformer 实测 GPU 的真实长度抽样见 24 步短测。[真实长度和资产](../data/ssm_shape_feasibility.json) · [GPU 参考](../data/benchmark_and_budget.json)。
- 【已直接核查】当前隔离环境可以发现 triton、einops，mamba_ssm、causal_conv1d、tilelang 未安装；H20 的 PyTorch SDPA 已运行，SSM fused scan、状态步更新、Mamba-3 Triton/TileLang 在该环境未核实。CUDA 架构或开源仓库的安装说明不能当作本机已通过门禁。本轮不更动依赖、不启动真实 Hybrid 训练。

## 最小可测设计

S0 纯双流 Transformer，S1 纯 Mamba，S2 先替换每流倒数第二个 Block 并保留靠近输出的一部分注意力（正式替换位置先锁），S3 同参数小 Transformer。每个模型共享现有 183 词表、条件前缀、因果状态、C0/C2。保留未替换的原层、原输入与映射、LM Head。SSM 模块的状态张量无法从 Q/K/V 矩阵逐元素复制，需新初始化；替换率很大时使用同随机初始化的 Transformer，而已训练 MatterGPT 仍作为独立部署参考。用首 EOS 条件下不同 batch、实际前缀长度、缓存逐位与主端点衡量，单独消融跨节点端点引用所需注意力的位置。

【主观估计】先查二进制依赖及单块 CPU/真实 H20 的小形状数值一致，GPU 工程 0.05–0.15 小时量级。只有在实际长度下有显存/时钟增量、端点位置 NLL 不明显变差，才进入约 0.5–1.5 GPU·h 的小匹配 Pilot（不授权执行）。SSD 与注意力公式的差异只是可检验方向，当前状态为技术候选。
