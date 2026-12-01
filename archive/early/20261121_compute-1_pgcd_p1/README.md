# PGCD P1｜作者权重与等预算强基线

**权重门 BLOCKED，CPU 前缀回归 PASS。** 官方公开 HF 模型是 132 词、397-token。Zenodo 双目标候选暂不能认证 183/415、词表 ID 和晶系接口。B1–B5 每臂回放 2,383 条真实序列时零误剪。M1-Reserve 是生成期预算规则，其单连通与周期格指数 1 的终止条件比当前 PGCD 的秩门更严。GPU3 和 GPU4 均未启动，生成与新增评价为 0。

1. [Weight Compatibility Audit](reports/Weight_Compatibility_Audit.md)
2. [M1-Reserve Source Audit](reports/M1_Reserve_Source_Audit.md)
3. [PGCD P1 Experiment Report](reports/PGCD_P1_Experiment_Report.md)
4. [Per-seed Results](pgcd/results/per_seed_results.csv)
5. [Statistical Comparison](reports/Statistical_Comparison.md)
6. [GO / STOP Decision](reports/GO_STOP_Decision.md)

[等预算设计](configs/paired_comparison_design.md) · [可重复 CPU 入口](configs/cpu_replay.sh) · [机器判定](pgcd/results/decision.json) · [SHA256](FILES_SHA256SUMS)
