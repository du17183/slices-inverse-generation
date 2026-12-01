# P39 CPU 实现门

**PASS。** P38 的 18 个选定 EOS 前缀只作工程测试。原生与增量 C2 mask 比较按集合，官方 Strategy 4 的节点/已覆盖图一致。EOS 终止、非 EOS 推进到第二端点、首 EOS 截断、源 Prefix 状态隔离全部通过。首次 CPU 断言把集合顺序当成了接口契约，修正断言后复跑通过，原日志保留。

真实模型两个不同长度前缀的条件与 KV prefill 在 CPU 与独立因果前向相符，logit 最大差 1.91e−6。分叉后主动写坏一个兄弟的 KV 行，另一个兄弟和父缓存值保持一致。真实冻结 q 的条件概率归一化、EOS 排除、抽样支持及零质量拒绝通过。Pilot 和 Confirmatory 种子域无碰撞，GPU 尚未在这段检查初始化。[CPU 审计](../data/cpu_gate.json) · [门禁代码](../src/cpu39.py) · [早期断言日志](../logs/cpu_gate_order_assert_attempt.log)
