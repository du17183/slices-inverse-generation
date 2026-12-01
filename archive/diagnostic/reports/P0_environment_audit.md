# P0 主机和环境

**PASS（源码与容量核查）。** compute-2 GPU0 NVIDIA H20，UUID GPU-REDACTED，总显存 97,871 MiB，驱动 580.178.04。初检 663 MiB，0% 利用率，有两个既有 Python 进程。180 个 CPU 逻辑核，内存 1.9 TiB，共享盘约 967 TiB 可用，主机根盘可用 0。产物、临时文件、CUDA/编译/绘图缓存位于共享盘本项目目录。

官方 main 94ef8e079b69c37138159805e3c701b8df87a5d7，独立 sparse checkout 为 detached HEAD，Git 状态为空。Python 3.10.12，复用共享盘 ALM 的 PyTorch 2.9.0+cu128，Pymatgen 2025.6.14，ASE 3.29.0。当前运行库缺 einops、NequIP 和 lightning，补充包仅进本项目独立依赖路径。执行设备及实际 GPU 显存另见运行日志。

[执行顺序](../configs/execution_plan.md) · [源码核查](P0_source_audit.md)。
