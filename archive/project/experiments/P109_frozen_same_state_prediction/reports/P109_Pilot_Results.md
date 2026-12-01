# P109 Pilot

**工程和统计放行均通过。** 256 个结构有完整 A1/A2/B/N 读出。冷启动和前向、分块保存总墙钟 **49.04 s**，其中 strict 冻结加载 **1.35 s**。4 CPU 线程，128 次 batch forward，1,024 行位置向量，shape [256, 4, 183]，FP32，Torch RNG 逐位一致。训练、采样、反向、GPU 都为 0。

| 预先登记统计，均值及结构配对 95% CI | Pilot |
|---|---:|
| 主终点合法 JS(AB)−JS(AA)，nat | 0.1562 [0.1365, 0.1766] |
| A–A 最大 logits 绝对差 | 0.0 |
| A–A 全词 JS P95 | 0.0 |
| 全词负对照 JS(AN)−JS(AA)，nat | 0.4771 [0.4417, 0.5106] |
| 训练 Pilot 独立结构 | 0.1569 [0.1280, 0.1872] |
| 验证 Pilot 独立结构 | 0.1556 [0.1286, 0.1841] |

主区间高于 0.010 nat，噪声和负对照也合格，因而只打开此前封存的 237 个独立 test 结构。比较阈值和组成未变。

[Gate 原始结果](../data/pilot_summary.json) · [FP32 原始 logits](../data/pilot_logits.npz) · [前向成本](../data/pilot_run.json) · [配对标签](../manifests/pilot_pairs.json)。
