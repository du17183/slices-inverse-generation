# compute-2 资源回执

【直接核查】初检 compute-2 物理 GPU0 H20，97,871 MiB，UUID `GPU-REDACTED`，已占 663 MiB。PID 2045021、2514654 各 322 MiB。未结束既有进程，也没有初始化本项目 CUDA。

CPU 为两个 socket 的 Intel Xeon Platinum 8457C，180 逻辑核，支持 AMX BF16。01:52:56 时允许 CPU 0–179，load average 30.47/28.32/28.30。内存 1.9 TiB，当时可用约 1.5 TiB。共享盘约 967 TiB 可用，根盘空余 0。根盘状态不能说明后续 SSH 握手失败的具体原因。

A 的实际 CPU 解码控制 worker PID 为 71950、71953、71954、71955。20/20 回执有完整输出。A 和结构分组命令的外层远端 PID 未单独保存。本任务后续启动模板保留 PID 和 exit 记录。
