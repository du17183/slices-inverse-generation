# P47 单种子试点资源检查点

2026-11-24 15:06（Asia/Shanghai）。四个新增训练臂均完成 2,000 次更新。GPU0 与 GPU3 对 64 条工程请求的完整 415 个 token 逐位一致。GPU3 在 GPU0 工作期间完成了 A0、A1、A2、A3 的 C0/C2 共 4,000 条正式采样，实际重叠 465.684 秒。两张卡的 P47 已记录持卡时间分别为 1240.415 秒和 465.684 秒，合计 0.473916 GPU·h。没有独立的全流程串行计时可用来估算实际加速倍数。

正式采样保存了 6,640/8,000 条请求，包括 1,000 条等训练耗时对照 A6T。13 个完整单元共 6,500 条已完成 CPU 重构流程。A6 C2 的首 140 条端点已保留。待完成 A6 C2 的 360 条与 A4 C0/C2 的 1,000 条。正式统计与判定等待全部配对单元。

GPU0 因新出现的 PID 662988 按资源守卫停止。后续 GPU3 入口因 PID 662990 在 CUDA 初始化前停止。15:06 的资源复核仍显示这两个进程在运行。GPU0 原已授权 PID 34559 同时存在。该时间点两张卡均无 P47 CUDA 上下文。CPU 以完整单元为顺序继续重构 A0/A2，复用原重构与匹配代码。

- [原始 GPU0 停止回执](../logs/gpu0_resource_stop_after_a6_partial/gpu_receipt.json)
- [GPU3 并行回执](gpu3_receipt.json)
- [跨卡工程逐位比较](gpu3_sampling_parity.json)
- [资源拦截日志](../logs/gpu3_recovery_controller.log)
- [CPU 重构接续日志](../logs/reconstruction_readiness.log)
