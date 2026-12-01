# P114 · C2 × K2 增量审计

**CONDITIONAL GO。** K2 与 C2 兼容，未筛合理 CIF +2.32 pp，最终输出只增加 +0.21 pp。默认 C2+MLE，D4 的模型扩展示例保留 PRA-MLE+D4。P114 全程 CPU，使用 P113 的 9,984 个候选、12 个 checkpoint，重新核验 6,608 个 CIF 文件。

- [Historical_Audit](reports/P114_Historical_Audit.md)
- [C2_K2_Compatibility](reports/P114_C2_K2_Compatibility.md)
- [Checkpoint_Verification](reports/P114_Checkpoint_Verification.md)
- [K2_Main_Effect](reports/P114_K2_Main_Effect.md)
- [Generation_Quality](reports/P114_Generation_Quality.md)
- [Material_Property_Analysis](reports/P114_Material_Property_Analysis.md)
- [Diversity_Analysis](reports/P114_Diversity_Analysis.md)
- [Compute_Cost](reports/P114_Compute_Cost.md)
- [GO_STOP_Decision](reports/P114_GO_STOP_Decision.md)

[全部配对效应](data/paired_statistics.csv) · [分训练 Seed](data/arm_mean_sd_by_seed.csv) · [CIF 索引](data/candidate_c2_replay_and_cif_index.csv) · [训练与推理成本](data/training_resources.csv) · [审计源码](src/) · [SHA256SUMS](SHA256SUMS)。

以固定环境 CPU 重算可运行 `bash src/reproduce.sh`。P113 原件和软件环境保持只读。
