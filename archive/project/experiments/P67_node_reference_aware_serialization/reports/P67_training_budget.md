# GPU 预算与资源账本

CPU 门未通过，本轮 Benchmark、训练与推理实际共 **0 GPU·h**。预算上限 4 GPU·h。compute-1 的物理 H20 0–3 与 UUID 已通过 NVML 名称查询留档，CUDA 逻辑编号仅在条件放行时才运行验证。本地受限环境的 NVML 查询起初无设备访问，宿主只读查询完成。没有调整其他进程。

仅按 P66 的历史账本把 12 次训练线性折算为 5 次，训练约 0.199 GPU·h。按 P66 18,000 请求 GPU 用量线性折算，3,000/5,000 条核心生成约 0.125/0.208 GPU·h。外部对照、冷启动和共享波动另计。这些是历史比例参考，不能代替 P67 Benchmark。

[compute-1 资源与进程快照](../logs/compute-1_resource_readonly.log) · [预注册](P67_preregistered_analysis.md)
