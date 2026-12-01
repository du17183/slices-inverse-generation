# P19 · 动态合法端点集合归一化辅助损失

**结论 STOP。** 175,912 个真实端点复现冻结合法集合和标签。158 个留出验证 Group ID 上，合法集合损失小幅下降，但低于预注册幅度，且相对加权端点 CE 未发现可靠的 Top‑1 改善。继续全 Transformer 训练的门槛未达到。

## 交付

- [合法集合、重复边与因果检查](reports/P19_legal_set_definition.md)
- [目标函数与数学分解](reports/P19_loss_derivation.md)
- [CPU 梯度与真实 M1 Logits 分组](reports/P19_cpu_gradient_analysis.md)
- [冻结主干 CPU 预筛选](reports/P19_frozen_backbone_pilot.md)
- [端点排序与候选数消融](reports/P19_endpoint_ranking_results.md)
- [概率质量与真值概率](reports/P19_probability_mass_analysis.md)
- [STOP 条件和七个问题](reports/P19_decision.md)
- [700 行完整指标表](reports/P19_experiment_summary.csv)

## 复核入口

[冻结设计](configs/design.sha256) · [数据及缓存 SHA](data/cache_manifest.json) · [全部结构配对区间](data/confirm_contrasts.json) · [同权重与零更新对照](data/complementary_analysis.json) · [机器判定](data/decision.json) · [历史文件校验](logs/historical_after.log) · [归档 SHA256](SHA256SUMS)

可在目录中执行 `sha256sum --quiet -c SHA256SUMS`。仅使用 CPU。P14–P18 的历史文件、原始权重、结构拆分和 C0/C2 解码均保留。本轮只拟合冻结特征上的输出头，没有生成或评价新的结构。
