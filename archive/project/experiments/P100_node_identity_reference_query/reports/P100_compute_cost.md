# P100-K 计算成本

## 表五 实测成本

| 方法 | 指针参数 | Q/K 之外的参数 | 更新参数 | 各 Seed 训练段 GPU·h | 独立头前向 s | 冻模采集段 s | 峰值 GiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Original | 98817 | 513 | 0 | 0.000000 | NOT AVAILABLE | 1.399 | 0.390 |
| B0 | 98304 | 0 | 98304 | 0.000767 | 0.395 | NOT AVAILABLE | 0.229 |
| Element | 115872 | 17568 | 115872 | 0.000841 | 0.116 | NOT AVAILABLE | 0.245 |
| Declaration | 138144 | 39840 | 138144 | 0.000547 | 0.053 | NOT AVAILABLE | 0.246 |
| NIAM | 155712 | 57408 | 155712 | 0.000615 | 0.056 | NOT AVAILABLE | 0.247 |
| NIAM_Control | 155712 | 57408 | 155712 | 0.000594 | 0.107 | NOT AVAILABLE | 0.269 |
| Role | 98496 | 192 | 98496 | 0.000450 | 0.049 | NOT AVAILABLE | 0.231 |
| Edge | 147456 | 49152 | 147456 | 0.000497 | 0.076 | NOT AVAILABLE | 0.231 |
| RCRQ | 147648 | 49344 | 147648 | 0.000535 | 0.062 | NOT AVAILABLE | 0.232 |
| RCRQ_Control | 147648 | 49344 | 147648 | 0.000534 | 0.058 | NOT AVAILABLE | 0.231 |
| ICRA | NOT AVAILABLE | NOT AVAILABLE | 0 | 0.000000 | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE |
| ICRA_Control | NOT AVAILABLE | NOT AVAILABLE | 0 | 0.000000 | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE |

【已直接核查】按所有 P100 进程启动至退出累计的保守持卡上界为 **0.054123 GPU·h**，低于 2.5。冻结采集 0.024822，训练 0.025052，联合 0.000000，独立头测试 0.004248 GPU·h。训练包括首次切片守卫退出的实际持卡，上一表按净训练段计。初始化、加载和写盘包含在持卡上界里。

GPU 物理 0、6 共享使用。计时仅代表此 compute-2 共享占用与小数据教师前缀。未测生产环境逐 token 解码、额外缓存和端到端吞吐。预算用 per-card wall cap 与持卡累计硬限额。

| 阶段 | 物理卡 | UUID | 含开销持卡 s | GPU·h | 退出码 |
| --- | --- | --- | --- | --- | --- |
| capture | 0 | GPU-REDACTED | 46.814 | 0.013004 | 0 |
| capture | 6 | GPU-REDACTED | 42.547 | 0.011819 | 0 |
| test | 0 | GPU-REDACTED | 8.284 | 0.002301 | 0 |
| test | 6 | GPU-REDACTED | 7.009 | 0.001947 | 0 |
| train | 0 | GPU-REDACTED | 11.265 | 0.003129 | 1 |
| train | 6 | GPU-REDACTED | 11.279 | 0.003133 | 1 |
| train | 0 | GPU-REDACTED | 37.861 | 0.010517 | 0 |
| train | 6 | GPU-REDACTED | 29.783 | 0.008273 | 0 |

[账本](../manifests/resource_ledger.json) · [资源快照](../manifests/preflight.txt) · [成本 CSV](P100_compute_summary.csv)
