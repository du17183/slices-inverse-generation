# P25 MatterGPT 梯度影响选择与非似然优化

**LESS STOP，Unlikelihood STOP。** LESS 的真实一步 Query 收益优于随机或长度分层，未稳定优于高 loss 选择。Unlikelihood 的负样本证书通过质量校验，完成四臂 800 条生成，C0/C2 均无合理且唯一的结构产出提升。

| 每 100 请求的合理且唯一结构 | U0 MLE | U1 随机认证负 | U2 高概率认证负 | U3 生成续写定位 |
|---|---:|---:|---:|---:|
| C0 | 45 | 43 | 45 | 45 |
| C2 | 85 | 83 | 83 | 83 |

只有 seed42 进入训练与生成。LESS 和负样本审计独立使用 42/43/44。冻结旧 Alex 语料未使用，测试集只比对 SHA。P25 新结果仅写本目录。未启动三种子正式训练、联合算法、DFT。官方源码、M1 权重、C2、历史评估和异常日志可追溯。

## 交付

- [LESS 源码](reports/P25_less_source_audit.md)
- [梯度范围、成本与稳定性](reports/P25_less_gradient_analysis.md)
- [数据选择和一步 Query 对照](reports/P25_data_selection_results.md)
- [Unlikelihood 源码](reports/P25_unlikelihood_source_audit.md)
- [负样本质量与独立重构](reports/P25_negative_sample_audit.md)
- [等更新与等真实监督训练小试](reports/P25_unlikelihood_pilot.md)
- [C0/C2 结构和代理表现](reports/P25_C0_C2_comparison.md)
- [算法差异与创新性](reports/P25_algorithm_comparison.md)
- [裁决](reports/P25_decision.md)
- [实验 CSV](reports/P25_experiment_summary.csv)

[预注册](configs/preregistered.md) · [历史身份核验](logs/history_integrity.log) · [逐请求与失败](data/per_request.json) · [释放记录](logs/resource_release.txt) · [归档 SHA256](SHA256SUMS)

小试初期的 CPU 入口索引、ALIGNN 导入、局部梯度读出和汇总异常均保留日志。修复后复用同一份 GPU 训练及生成记录。成功训练与采样约 191.31 秒，0.0531 GPU·h，H20 3 卡已释放。
