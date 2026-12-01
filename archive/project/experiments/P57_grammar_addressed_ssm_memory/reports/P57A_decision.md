# P57-A 判定 · GO

**H20 工程门通过，可以申请 P57-B 单 Seed Pilot。** compute-2 物理 GPU 0，UUID `GPU-REDACTED`，4 次累计持卡 107.25 秒，0.029791 GPU·h。

前两次实跑均通过 CUDA 核和零门，停在整模参考夹具。首次混用了 CPU 地址索引和 CUDA 张量，第二次缺读出函数导入。修复后让 CPU 与 H20 共用同一参考函数，再在原物理卡复核。每次失败和持卡计入封存。 [首次日志](../logs/gpu_attempt_001.log) · [第二次日志](../logs/gpu_attempt_002.log)


| 硬门 | CPU | H20 |
| --- | --- | --- |
| 原模型、零门、Top-k 和 C2 | PASS | PASS |
| 公式、生产核与增量 SSM | PASS | PASS |
| 实际记忆、寻址和 logits | PASS | PASS |
| 两层事务、EOS、批内隔离 | PASS | PASS |
| 因果与未来信息 | PASS | PASS |
| 实际延迟、吞吐和显存 | — | PASS |

GA-SRM 沿用冻结 MatterGPT 的词表 Head。输入元素正式声明时写节点槽；读完合法 U 后取其历史槽用于下一步 V。记忆地址不依赖目标 U 或 V。作用域包括同设备实码测试，未经训练的读地址命中仅有工程含义。

[CPU 与 GPU 核差](P57A_ssm_cache_equivalence.md) · [结构接入](P57A_architecture_implementation.md) · [时延](P57A_latency_analysis.md) · [显存](P57A_memory_cost.md) · [P57-B 草案](P57B_training_preregister.md)

## 最终问题

| 问题 | 答复 |
| --- | --- |
| 1–2 | 实现遵守冻结 H5 路径。SSM State 更新为 S←exp(ΔA)·S＋ΔxBᵀ，H20 对独立参考最大差 8.94e-08。 |
| 3–6 | 合法元素声明后按声明序号写。预测 U 时无已知地址。消费合法 U 后按其节点 ID 读历史向量辅助 V，未声明槽无效。 |
| 7–10 | 68,330 次归档地址读取全部对齐。真实最长跨度夹具 P46:43:M3:C2:300 的 U 查询距节点声明 404 Token。 关闭逐位一致，增量 logits 最大差 7.63e-06，节点向量最大差 2.62e-06。 |
| 11–15 | 两个分支和两层回滚精确复原，另一请求扰动不影响同批第一条。合法 EOS 接受，非法前缀及 EOS 后输入拒绝。后缀改变只在消费后影响检索。 |
| 16–18 | H20 FP32 及 BF16 投影核正确。P50 单步开销增加 10.5%–14.8%（相对同缓存路径），节点容量每槽 512 B，生产节点表加 SSM 每请求 18 KiB。 |
| 19–20 | 走禁用旁路时不调 SSM 与 Node Memory；主动将 α 设为零的诊断前向仍计算参考路径。工程门允许申请 P57-B，生成收益待独立验证。 |
