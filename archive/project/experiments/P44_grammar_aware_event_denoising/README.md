# P44｜完整结构事件去噪

**STOP。** Seed 42 的三臂训练、768 条配对生成、CPU 重构、结构去重和统计均已完成。D3 在相同完整事件恢复任务上优于普通跨度，后续条件 NLL 和联合 C2 门未通过。当前版本无需扩大到三个训练 Seed。

| 臂 | C0 合理唯一/128 | C2 合理唯一/128 | C2 合理唯一/min | C2 形成能代理 MAE（eV/atom） |
| --- | ---: | ---: | ---: | ---: |
| M0 | 45 | 103 | 42.87 | 0.8325 |
| M1 | 15 | 101 | 56.18 | 0.8890 |
| M2 | 26 | 104 | 67.66 | 0.9524 |

compute-1 H20 GPU1 结束时 0 MiB 且无进程。正式运行用 0.19840 GPU·h，连同 CUDA 前失败预检保守累计 0.20058 GPU·h。每臂 B 有效监督 1,390,734 词元，A 802,365 词元。活动更新计时最大相差 1.53%，固定 M0 为等标签数的下一词 MLE，未比较 B 全标签 MLE。结果限一个训练 Seed 和冻结代理评价。

## 文件

- [最终判断与 15 问](reports/P44_decision.md)
- [全部六格生成与配对区间](reports/P44_generation_results.md) · [逐指标 CSV](reports/P44_experiment_summary.csv)
- [共同任务预训练](reports/P44_training_results.md) · [条件微调](reports/P44_conditional_finetuning.md)
- [几何、多样性、训练集外](reports/P44_diversity_novelty_analysis.md) · [端到端效率](reports/P44_compute_efficiency.md)
- [实验锁及预算](reports/P44_experiment_design.md) · [GPU、CPU 与有效词元](reports/P44_compute_budget_audit.md)
- [初始化、回归及失败档案](reports/P44_initialization_and_implementation_audit.md) · [目标与因果](reports/P44_denoising_objective_audit.md) · [分组审计](reports/P44_dataset_split_audit.md)
- [相关工作与论文范围](reports/P44_novelty_audit.md)

训练权重、优化器、日志、原始 Token、逐样本结构、CIF 与指纹均在 [runs](runs/)。[预注册哈希](config/prereg.sha256) · [校验回执](data/verification.json) · [归档 SHA256](SHA256SUMS)。运行缓存不计入归档清单。
