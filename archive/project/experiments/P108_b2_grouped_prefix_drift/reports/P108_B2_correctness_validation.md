# B2 CPU 正确性验收

| 检查 | 结果 | 证据边界 |
|---|---|---|
| P107 源码与锁 | PASS | 15 个哈希全一致，检查关键 import 来源 |
| 真实 FP32 模型 | PASS | weights-only、strict CPU load，C2/训练合同/词表 SHA 对齐。实际 forward 0 |
| 默认与回退 | PASS | B2 默认，B0 配置可切换。两者逐步对原 P107 同方法 |
| 请求 ID 与消亡 | PASS | 多请求有序补入，空批、单请求、长短混合、提前 EOS、窗口闭合，取消可追踪 |
| KV 槽位、C2 和记账 | PASS | 行重排、动态进入、复用、状态隔离与逐 Token Mask parity |
| 概率与 RNG | PASS | CPU 合成逐步校验原 logits、过滤支持、概率及 sampled Token。随机流以请求身份和位置取数 |
| 断点、损坏与异常 | PASS | B0/B2 中途保存恢复，包含已结束/取消/排队请求。坏 SHA、错身份及注入异常覆盖 |
| 测试 | 22+7 PASS | 原 22 项含 8,300 位置历史 mask，新增 7 项对接；确定性比较各 23 CPU 合成请求 |
| 生产 GPU 验收 | 待授权 | 新接入和恢复路径未在真实 GPU 执行 |

【已直接核查】原 P107 CPU 测试依赖同架构随机小模型与合成数据。原测试集里的 B3 toy 回归只是复用冻结 CPU 测试覆盖，P108 未创建 B3 实验或执行任何真实 B3 路径。[本轮日志](../logs/scheduler_cpu.log) · [FP32 strict load](../logs/locked_entrypoint_cpu.log) · [测试源码](../src/scheduler_tests.py) · [B0 配对](../data/wrapper_parity_B0.json) · [B2 配对](../data/wrapper_parity_B2.json)。
