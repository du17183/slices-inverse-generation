# 结构属性接口回归

【已直接核查】 真实 v4.0.2 MatterGPT CPU 类的小尺寸实例通过 16 项测试。用 `weights_only=True` 在 CPU 严格加载真实 seed 42、183 词表、415 上下文、51,370,496 参数的 P14 eform 权重。真实规模仅做静态加载。工程运算采用小尺寸随机参数和合成张量，未对真实模型作训练或生成。

- 原正向 logits / loss / embedding 等价。训练模式下 λ=0 的输出及 RNG 等价。
- 修改属性或晶系 embedding 至 NaN 未影响结构预测。隐藏标签只进入损失。EOS 后改 token 未改变 EOS 预测，测试容差 rtol 1e−6、atol 1e−7。
- 拒绝左 padding、错误首个 EOS、有效标签 NaN/Inf。0 eV 参与梯度。缺失 NaN 由布尔掩码排除，整批缺失回传零。
- 回归梯度抵达两个共享栈，未到属性/晶系 embedding 与 LM Head。总梯度满足小模型 L_MLE+λL_Huber 的线性叠加。
- 不含真实端点上的梯度冲突、训练前后表征探针、GPU C2 生成回归。这些结果须在科学门通过后对真实数据取得。

[实现](../src/bsp.py) · [测试](../src/test_bsp.py) · [日志](../logs/CPU_contract_tests.log)
