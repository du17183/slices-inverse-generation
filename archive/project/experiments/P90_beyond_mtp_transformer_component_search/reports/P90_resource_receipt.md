# P90 持卡账本

| 主机 | 卡号 | UUID | 类型 | 面板 | 持卡段 | 累积秒 | GPU·h | 非零退出 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| compute-2 | 0 | GPU-REDACTED | generate | budget | 1 | 567.250 | 0.15757 | 0 |
| compute-2 | 0 | GPU-REDACTED | generate | c0 | 1 | 192.725 | 0.05353 | 0 |
| compute-2 | 0 | GPU-REDACTED | generate | dev | 1 | 1629.745 | 0.45271 | 0 |
| compute-2 | 0 | GPU-REDACTED | generate | test | 1 | 650.686 | 0.18075 | 0 |
| compute-2 | 0 | GPU-REDACTED | train | 所有训练臂 | 11 | 2037.557 | 0.56599 | 0 |
| compute-2 | 6 | GPU-REDACTED | generate | budget | 1 | 527.071 | 0.14641 | 0 |
| compute-2 | 6 | GPU-REDACTED | generate | c0 | 1 | 170.489 | 0.04736 | 0 |
| compute-2 | 6 | GPU-REDACTED | generate | dev | 1 | 1675.357 | 0.46538 | 0 |
| compute-2 | 6 | GPU-REDACTED | generate | test | 1 | 533.870 | 0.14830 | 0 |
| compute-2 | 6 | GPU-REDACTED | train | 所有训练臂 | 10 | 1845.163 | 0.51255 | 0 |

资源管理员账本计入冷启动、必要模型加载、持卡期间 IO 和任何失效尝试。重构和 ALIGNN 在 CPU 上流水执行，其工作量由每阶段回执另行计量。

[GPU账本](../logs/gpu_budget.json) · [逐段进程观测](../logs/gpu_observations.jsonl)
