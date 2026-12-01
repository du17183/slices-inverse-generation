# 计算成本

总 GPU 持卡 1.198245 GPU·h，预算 2 GPU·h。两卡为 compute-2 物理 0、5。CUDA 计时、进程已执行租约、CPU 资源分别报告。所有模型使用同宽主干推理。融合和载入计入持卡，K2 训练辅助头在实际生成图之外。

| 阶段 | 卡 | UUID | 秒 | GPU·h | 退出 |
|---|---|---|---|---|---|
| benchmark | 0 | GPU-REDACTED | 80.49 | 0.02236 | 0 |
| develop | 0 | GPU-REDACTED | 840.90 | 0.23358 | 0 |
| develop | 5 | GPU-REDACTED | 838.94 | 0.23304 | 0 |
| formal | 0 | GPU-REDACTED | 1286.98 | 0.35750 | 0 |
| formal | 5 | GPU-REDACTED | 1266.37 | 0.35177 | 0 |

| CPU阶段 | worker | 请求 | 墙钟秒 | 超时 |
|---|---|---|---|---|
| develop | 36 | 9700 | 1070.51 | 1 |
| formal | 36 | 18000 | 1303.02 | 1 |

吞吐按从本臂第一批生成至本臂末条重构判定的混合队列墙钟，再计匹配耗时。跨设备和其他任务负载会影响观测值。设备事件、generation wall、reconstruction CPU 和匹配时间见 CSV。[完整账本](../metrics/resource_ledger.json)
