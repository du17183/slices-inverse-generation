# P24 ICL-SC 与 Rho-1 的 MatterGPT 迁移

**ICL-SC STOP，Rho-1 BLOCKED。** ICL-SC 的单种子验证改善随预算口径变化，也未提高固定 C0/C2 的合理唯一结构产出。Rho-1 的选择规则联合对照已通过合成 CPU 测试，缺少可认证的目标参考模型。

| 指标 | ICL-SC | 全序列 I0 | 固定前缀 I1 |
|---|---:|---:|---:|
| 150 步长序列 NLL | 1.610356 | 1.618225 | 1.624818 |
| 等 203,263 真实监督 token 长序列 NLL | 1.610497 | 1.591504 | 1.597789 |
| C0 合理且唯一/100 | 43 | 45 | 54 |
| C2 合理且唯一/100 | 84 | 87 | 88 |

Joint seed 42 小试使用 compute-1 H20 GPU3。成功训练、生成和预算重放共计 228.49 秒的单卡流程（约 0.0635 GPU·h）。另有一次在首个更新前失败的初始化，准确持卡时长未记录。两次生成入口导入失败均在 CUDA 启动前，保留原日志；完成后 GPU3 为 0 MiB 且无计算进程。全项目没有引入外部语料、改模型结构、改冻结数据或复用测试集选参。冻结 SHA 已核对。未进行 I3、S4、联合训练、额外种子、DFT。

## 交付

| 报告 | 文件 |
|---|---|
| 两种官方源码和发布身份 | [P24_algorithm_source_audit.md](reports/P24_algorithm_source_audit.md) |
| 280,033 条数据的来源、词表、解析、EOS 和重合 | [P24_dataset_expansion_audit.md](reports/P24_dataset_expansion_audit.md) |
| Rho-1 参考模型资格 | [P24_rho1_reference_model_audit.md](reports/P24_rho1_reference_model_audit.md) |
| Selective LM 实现和数学测试 | [P24_selective_lm_implementation.md](reports/P24_selective_lm_implementation.md) |
| ICL-SC 实现和 CPU 合同 | [P24_icl_sc_implementation.md](reports/P24_icl_sc_implementation.md) |
| 四臂小试，等更新、等真实监督、近等训练时间 | [P24_icl_sc_pilot.md](reports/P24_icl_sc_pilot.md) |
| SLM 阻塞记录 | [P24_selective_lm_pilot.md](reports/P24_selective_lm_pilot.md) |
| C0/C2 的 800 条端点评价 | [P24_C0_C2_generation_comparison.md](reports/P24_C0_C2_generation_comparison.md) |
| 阶段裁决 | [P24_decision.md](reports/P24_decision.md) |
| 机器可读实验汇总 | [P24_experiment_summary.csv](reports/P24_experiment_summary.csv) |

[预注册](configs/preregistered.md) · [逐请求](data/per_request.json) · [资源释放](logs/resource_release.txt) · [历史核验](logs/historical_integrity.log) · [新归档 SHA256](SHA256SUMS)
