# P70 C2 多样性回溯审计

**整体几何下降已复现，组成／拓扑／同拓扑几何归因仍为 INCONCLUSIVE。** 等量每臂 83 个时 P30-A 几何距离 0.451206→0.351858，两臂共同成功的 83 个请求差 -0.001349。C2 额外纳入 163 个合理唯一结构，加入后使整体形状距离分布更集中。严格同组成没有两臂均≥2的层。

在 compute-1 CPU 完成，GPU·h=0。P16 的 101/244 与 P30-A 的 83/247 分开。P69 固定候选池独立审计。

CPU 复算入口为 `bash configs/reproduce_cpu.sh`，仅在新实验目录写入派生结果。

[最终裁决和25项回答](reports/P70_final_decision.md) · [端点构成与数值分解](reports/P70_composition_decomposition.md) · [图](figures/sample_size.pdf) · [CSV](reports/P70_experiment_summary.csv) · [文件哈希](SHA256SUMS)
