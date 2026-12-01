# 自然生成配对请求与预算

开发 C0/C2/T1.08 各 300。开发组成覆盖上限 0，因此锁定预算内可行的最大配对规模。正式每臂 1500，开发请求不重复用于正式比较。预计持卡 0.704 GPU·h（高分位余量）。T1.08 与同开发请求条件共享，只作探索性参考。

compute-1 实际进入设备 0, 2。NVML 复核 UUID、显存与 compute mode 后用共享模式，未修改其他任务。从 GPU 子进程启动到释放累计 1437.18 卡秒（0.3992 GPU·h），4 GPU·h 硬上限。

[输入权重与配置](../manifests/input_lock.json) · [正式样本冻结](../manifests/formal_freeze.json) · [设备及持卡账本](../logs/leases.json) · [模型调用和峰值显存](../logs/gpu_inference_accounting.csv) · [释放检查](../logs/host_gpu_release.txt)
