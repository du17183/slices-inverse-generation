# B2 冻结性能参考

【已直接核查】以下为 P107 同一 240 请求三次重复的中位数，重复计时复用请求。

| 方法 | 生成秒 | 请求延迟 P95 秒 | 合理唯一 CIF/min | 物理解码行步 |
|---|---:|---:|---:|---:|
| B0 静态 | 25.705 | 24.348 | 89.846 | 99,600 |
| B1 活跃行 | 23.959 | 22.732 | 91.037 | 54,118 |
| B2 连续批 | 20.739 | 19.047 | 93.316 | 54,118 |
| B3 历史感知 | 21.944 | 20.418 | 92.450 | 54,118 |

B2 的生成段时间下降 **19.3%**，计入公共 P96 与查重约 107.856 秒后串行合理唯一吞吐提高 **3.86%**。B2/B0 三次生成用时比 0.627/0.807/0.806。每臂 200/240 合理唯一 CIF，190/240 共同库外。峰值 KV 520 MiB，对照 B0 同为 520 MiB。P107 90 个旧批合计 371,176/747,000 已完成后空耗行步（49.69%）。P107 原均值/端点证明的范围是 GPU 冒烟 300/300 与正式 3,600/3,600，全阶段 0.166150 GPU·h。短窗诊断有 OOM，单 kernel 时间不完整。

【局限】B2 仍包含张量搬运和混龄 padding。历史 GPU 数字只刻画原 P107 系统。本轮新增包装及快照无 GPU 性能样本，GPU 账单 **0**。[吞吐](../../P107_c2_aware_active_row_scheduling/reports/P107_throughput_analysis.md) · [请求延迟](../../P107_c2_aware_active_row_scheduling/reports/P107_latency_analysis.md) · [CIF 计量](../../P107_c2_aware_active_row_scheduling/reports/P107_generation_results.md) · [资源](../../P107_c2_aware_active_row_scheduling/reports/P107_compute_efficiency.md)。
