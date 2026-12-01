# 实现与 P56 数学对应

采用 P56 的 H5 真实源码。令 z = P(h)，每个头 x、B、C、Δ 来自 z，Δ = softplus(Δ_raw)，A = −exp(log_decay)。S_t = exp(ΔA)·S_(t−1) + Δ·xBᵀ，y_t = S_t·C。W 保存已声明节点 z。残差通过原来的 read、out、core.base 与 up 进入 h，外层 α 为唯一可训练标量门，内层 gate 保持 P56 的常数 1。未改变条件流和原 LM head。此递推没有扩展、独立 RMSNorm 或因果卷积，卷积状态为恒等零字节。不在冻结原型上额外加入 Mamba-2 的卷积、门或全块归一化。

生产候选核使用 FP32 状态和规约，支持 FP32 或量化为 BF16 的投影操作数。用官方固定 SSD 最小分块实现独立求解。仅将其测试例程的可选 fast import 排除，使用原始函数体。完整注意力与步进注意力算子共用固定权重，双条件的第一个 KV 位置单独保留。 [GPU 核](../src/triton_core.py) · [参考式](../src/recurrence.py) · [官方参考](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/modules/ssd_minimal.py)
