# 损失、初始化与梯度验证

标准 EML 为完整序列 log-sum-exp 加均匀视图权重，τ=1。目标等价于最小 NLL + log(2) − log(1+exp(−|差值|))，单视图梯度权重为 softmax(−NLL)。这是 K=2 认证集合内的条件边缘化。等长视图使用和 MLE 相同的外层组权重，维持原模型的 token 产生分布和解码规则。

CPU 测试逐位匹配 P62 B2 损失和梯度，也检查 EOS/填充、最小值同值、固定索引反传。GPU 冒烟各臂 24 更新并检查参数变化。A5 重新载入完整参数与优化器状态，逐位比较参数。冻结主干因果性比对结果为 0.0。[测试源](../tests/test_loss63.py) · [GPU 日志](../logs/benchmark_gpu0.log) · [账本](../metrics/benchmark.json)。
