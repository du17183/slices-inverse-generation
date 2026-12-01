# P81 · 运行期设备安排补充

正式主测试在 compute-2 GPU0 上按原锁继续，其启动和结果保留。用户随后增加物理 GPU5 和 GPU7。GPU5 运行预先固定的等 Token 和等时评价，GPU7 运行预先固定的双目标响应。两个面板沿用独立请求、已有检查点和不变 C2 接口。同一面板内所有模型在同一张 H20 上对照。该安排不改原 4 GPU·h 全任务上限，三卡用时相加。不主张 H20 间逐位等价。

[资源追加记录](../configs/multi_gpu_amendment.json) · [资源追加 SHA](../manifests/multi_gpu_amendment.sha256)。
