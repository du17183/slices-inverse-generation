# P107 CPU 正确性

【已直接核查】CPU 22/22 PASS。覆盖同时/提前/错峰 EOS、空批、单请求、C2 终止、超时/出错/取消、补入和连续紧凑、槽位复用、RNG 行排列不变、B3 的年龄公平与可观测状态、closure/EOS 临界。对隐藏维度16、两条件流的同结构随机小模型，逐层 K/V 和位置重排近浮点一致，四臂及两个控制逐请求序列、mask、过滤后 support、EOS 和终止原因全部一致。注入失败请求仍保留。

同一 P104 真实批保存的 20×415 个位置比较 legacy 规则和优化 C2 掩码，8,300/8,300 合法集合一致且归档采样 token 均在支持内。该测试不需要任何实际 GEMM 或 MatterGPT 权重推理。CPU mock 的权重与真实冻结 checkpoint 完全分开。

映射不变量是每次调度/压缩通过原 Request ID 验证 SlotRegistry。B2/B3 批形状可变，绝对 PosEmb 取请求位置而不是迭代号；Slab 仅访问每请求已经写入的 prefix，通过 attention mask 排除旧槽尾部。B1 重排所有 K/V 和条件，不转移 Python Prefix 的归属。请求级 PCG 流和一个固定归一化概率实现构成同 seed 的新配对合同。CPU 测试未建立 GPU 数值等价，后者需独立证据。

[单元日志](../logs/cpu_mock_attempt1.log) · [CPU 验收](../manifests/cpu_gate.json) · [完整测试](../src/cpu_tests.py)
