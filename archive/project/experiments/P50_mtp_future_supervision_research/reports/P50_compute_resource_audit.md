# H20 资源审计

P50 附件 H 明确授权 compute-2 物理 GPU0、5，共享可用，阶段串行，累计≤6 GPU·h。开工读取 0 卡 UUID GPU-REDACTED，可用 96,959 MiB，已有 PID 2045021、2514654 各 322 MiB；5 卡 UUID GPU-REDACTED，可用 14,165 MiB，已有 PID 940696 占 83,448 MiB。两卡当时瞬时利用率 0%。选 0 共享，单进程 Torch allocator 限制总显存 35%，保护其他任务。计划 batch32，按真实峰值核查；24 个固定物理 CPU 核用于结构后端。180 逻辑核，内存可用约 1.4 TiB。compute-2 根盘无可用空间，缓存、权重和输出放项目共享盘（可用约 965 TiB）。启动前及运行快照、每个阶段预算与实耗另存 data。
