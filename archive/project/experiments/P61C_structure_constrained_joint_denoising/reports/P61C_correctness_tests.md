# CPU 与 GPU 工程门

【已直接核查】P61-C 7 项 CPU 正式测试通过。包含枚举支持/归一化、10,000 次样本频率、单角色边际、固定编号自环、无支持报错、C2 覆盖失败、混合长度、局部修复、目标扰动不变、以及关闭约束原 sampler 逐位。附加 Mosaic 12 项官方 CPU、CFG gap 的 4 项均通过。实际 32 请求工程样本的 A1/A2/A3/A4/A5 合理输出分别 29/29/31/31/31，五臂首次均固定 Token 32/32。正式概率逐条检查归一化，错误和自环均独立处理。

[CPU 记录](../logs/cpu_gate_001.log) · [GPU 门](../metrics/gpu_smoke_gate.json) · [测试源码](../tests/test_joint61.py)
