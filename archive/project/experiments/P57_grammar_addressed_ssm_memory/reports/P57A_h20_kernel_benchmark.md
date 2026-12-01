# H20 真实内核

**执行正确性 PASS，性能门 PASS。** compute-2 物理 GPU 0，UUID `GPU-REDACTED`，4 次累计持卡 107.25 秒，0.029791 GPU·h。

前两次实跑均通过 CUDA 核和零门，停在整模参考夹具。首次混用了 CPU 地址索引和 CUDA 张量，第二次缺读出函数导入。修复后让 CPU 与 H20 共用同一参考函数，再在原物理卡复核。每次失败和持卡计入封存。 [首次日志](../logs/gpu_attempt_001.log) · [第二次日志](../logs/gpu_attempt_002.log)

部署 Torch 2.9.0+cu128，runtime 12.8，Triton 3.5.0，capability [9, 0]。
GPU 固定权重前向保存原 415 上限。512 用同维度独立 SSM。节点额外的 32 槽仅仓位压测。已完成 30 个测量组。原模型、P56 SSM、节点记忆及完整组合等算例详见原始表。 稳态方案为五次预热后交错三十次，分别记 host wall 和 CUDA event span。Profiler 选择代表长度，显卡归还前后保存 NVML 状态。

| 输入投影 | 首次 s（JIT＋执行） | 第二次 ms |
| --- | --- | --- |
| FP32 | 6.3130 | 0.302 |
| BF16 | 0.3060 | 0.172 |
冷缓存内 kernel warmup compile 与实际调用分别计时。首条编译也包含编译系统初始化。

| 输入 | 长度 | 纯 JIT s | 首次 kernel 调用 ms |
| --- | --- | --- | --- |
| FP32 | 1 | 1.6979 | 828.065 |
| FP32 | 32 | 0.2582 | 0.895 |
| FP32 | 64 | 0.3063 | 0.805 |
| FP32 | 128 | 0.2925 | 1.683 |
| FP32 | 256 | 0.2567 | 0.980 |
| FP32 | 415 | 0.3102 | 0.919 |
| FP32 | 512 | 0.3115 | 0.950 |
| BF16 | 1 | 0.2499 | 0.761 |
| BF16 | 32 | 0.3737 | 0.877 |
| BF16 | 64 | 0.2784 | 0.793 |
| BF16 | 128 | 0.2611 | 0.748 |
| BF16 | 256 | 0.2469 | 0.811 |
| BF16 | 415 | 0.2565 | 1.021 |
| BF16 | 512 | 0.2281 | 0.877 |

本轮独立作者 SSD 对照采用其最小数学实现。P56 无卷积适配器由专用 Triton 核执行。

[GPU 日志](../logs/gpu_attempt_003.log) · [设备映射](../benchmarks/environment.json) · [CUDA 原始计时](../benchmarks/steady_timings.jsonl) · [JIT 明细](../benchmarks/supplemental/jit_compile_only.json) · [进程释放](../benchmarks/processes_after.csv)
