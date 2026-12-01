# GPU 与 CPU 实测账本

| 设备 | 用途 | 物理卡持有 s | 状态 | 启动前使用率% |
| --- | --- | --- | --- | --- |
| 0 | train85.py benchmark | 49.390 | 0 | 0 |
| 6 | train85.py benchmark | 61.868 | 0 | 0 |
| 0 | train85.py train MLE | 170.142 | 0 | 0 |
| 6 | train85.py train Canon | 223.042 | 0 | 0 |
| 0 | train85.py train K2 | 167.042 | 0 | 30 |
| 6 | train85.py train DenseFormer | 181.365 | 0 | 10 |
| 0 | train85.py train ResFormer | 164.485 | 0 | 9 |
| 6 | train85.py train GatedAttention | 171.616 | 0 | 0 |
| 6 | train85.py benchmark_canon | 17.753 | 0 | 0 |
| 6 | train85.py train Canon | 210.294 | 0 | 0 |
| 6 | generate85.py dev | 235.636 | 0 | 0 |
| 0 | generate85.py dev | 205.710 | 0 | 0 |
| 6 | generate85.py test | 637.448 | 0 | 0 |
| 0 | generate85.py test | 584.167 | 0 | 0 |
| 0 | generate85.py c0 | 83.848 | 0 | 0 |
| 6 | generate85.py c0 | 80.495 | 0 | 0 |

| 面板 | 记录数 | 重构墙钟 s | 单请求上限 s | GPU 固定语法块 |
| --- | --- | --- | --- | --- |
| dev | 3100 | 341.30 | 90 | C2 |
| test | 9500 | 1000.84 | 90 | C2 |
| c0 | 800 | 109.57 | 90 | C0 |

计算合计 3244.3005 持卡秒。90 秒原生重构超时保留在分母。

[资源原始记录](../logs/gpu_budget.json)。
