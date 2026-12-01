# 资源与 GPU 时间分解

compute-2 物理 GPU6，UUID GPU-REDACTED，实际持卡 **0.166150 GPU·h**。CPU 单测、审计、P96 与结构匹配不计卡时。每一阶段的持卡账本含冷启动，从受保护子进程开始到退出释放检查。用户硬上限 1.5 GPU·h。其他共享进程未改变。

| 调度 | 显存峰值 allocated MiB | KV MiB | 行/位置 padding 槽 | K/V 复制 MiB | 调度 CPU s |
|---|---|---|---|---|---|
| B0 | 761.11 | 520.00 | 0.0 | 0.00 | 0.167 |
| B1 | 800.18 | 520.00 | 0.0 | 43032.88 | 0.100 |
| B2 | 793.58 | 520.00 | 10653352.0 | 1136176.19 | 0.116 |
| B3 | 1105.58 | 832.00 | 6018176.0 | 849938.50 | 1.301 |
| B2-resident | 1105.58 | 832.00 | 10957821.0 | 1158669.94 | 0.135 |
| B3-noC2 | 1105.58 | 832.00 | 6090809.0 | 854478.12 | 1.246 |

复制字节按实现读写语句累计，与 GPU memory throughput 或复制时间不能直接互换。B1 每次删行后复制全部层的已写前缀，B2/B3 同 conditional prefill、相同 ragged SDPA 和 cache gather。共享设备利用率和温度只作为环境证据。GPU 小时的单臂产出用同步测量窗口计费，冷启动和跨臂公共编排不分摊到单臂，该项与总持卡账本分别保留。短窗 profiler 进入 B2 时 OOM，纯 kernel 耗时不完整。独立诊断入口漏设 inference_mode，正式入口已经使用它。小张量 CPU 对照核查缓存是否追踪梯度。失败未重跑，所有正式计时在该诊断启动前已完成并释放 GPU。 [原始失败日志](../logs/kernel_diagnostic_gpu.log)

[GPU 账本](P107_gpu_resource_ledger.csv) · [资源快照](../manifests/resource_preflight.json) · [运行前成本核算](../manifests/formal_budget_estimate.json)
