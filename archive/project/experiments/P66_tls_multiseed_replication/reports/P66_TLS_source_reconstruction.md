# P62 原实现复现

【已直接核查】调用原 serialize62.build 按历史归档逐项比对，Train/Val/Test 1,847/238/238 共 2,323 条完全相等。DFS 只用于历史回放，正式 A2 复用 P62 的 BFS。初始化 SHA 为 **ec952a4de9e207b4686e3ae16f195243f64dc3b0f88ebe1108aa63aaa8f5230e**。事件解析来自 P43，依赖、遍历、增量代价、证书和 C2 回放均为 P62 原函数。

首轮 CPU 预检使用完整 SLICES 构造器，触发自动权重解析并遇到远端失败。正式 CPU 等价核对改为调用同一原生 from_SLICES 解析方法，后续重构使用已有本地权重。失败日志保留。[serialize62.py](../../P62_serialization_marginal_likelihood/src/serialize62.py) · [P62A_serialization_algorithm.md](../../P62_serialization_marginal_likelihood/reports/P62A_serialization_algorithm.md) · [freeze66.py](../src/freeze66.py) · [input_lock.json](../manifests/input_lock.json) · [freeze_native_constructor_blocked.log](../logs/freeze_native_constructor_blocked.log)
