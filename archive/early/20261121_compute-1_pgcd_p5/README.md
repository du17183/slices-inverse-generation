# PGCD P5 · RAPG

**STOP，归档为周期图可达性分析。** RAPG 能在受限穷举中安全排除 M1-Reserve 漏掉的前缀，但新图证书在 3,000 条真实历史轨迹上没有屏蔽 M1 放行的词。相同语义的 CPU 检查增加约 28.55 μs/Token。没有申请四臂生成。[最终决定](reports/P5_GO_STOP_Decision.md)

| 检查 | 结果 |
| --- | --- |
| P0–P4 历史封存 | 5 份清单、380 个文件哈希全通过 |
| 独立受限穷举 | 20,009 组合，额外拒绝 9,617 个，RAPG 误剪 0/9,737 |
| 真实合法回放 | 2,383 条，342,100 次逐 Token 检查，误剪 0 |
| 历史边界 | 158 个 P2、13 个归档、413 个内容词的秩 0 原例，另加 4 个低秩控制。176 个中 114 个终止合法，全部保留 |
| 真实历史遮罩 | 3,000 条轨迹，新循环/覆盖联合与轴见证规则增加排除 0。raw 的索引拦截已由原生 M1 覆盖 |
| 计算范围 | compute-1 CPU。没有连接 GPU、运行新生成、训练、重建或 DFT |

- [M1 与统一终止器审计](audit/M1_Reserve_And_Terminator_Audit.md)
- [技术报告](reports/P5_Technical_Report.md)
- [数学证明与穷举](exhaustive/safety_report.md) · [安全报告](reports/P5_Safety_Report.md)
- [开销和内存](rapg/complexity_analysis.md) · [简报](reports/P5_Complexity_Report.md)
- [相关工作和算法区别](reports/P5_Novelty_Audit.md)
- [历史封存哈希](audit/hash_verification.json) · [冻结输入](audit/source_manifest.json) · [本轮产物 SHA256](FILES_SHA256SUMS)

复查代码与入口在 [CPU 配置](rapg/configs/cpu_env.sh)。穷举、回放和历史全掩码的源码都在 [测试目录](rapg/tests/)。测试脚本使用独占创建文件。需重跑时，在独立副本中建好 `exhaustive/`、`replay/`、`comparison/` 和配置要求的 `runtime/`，避免覆盖本轮结果。历史资产全程只读。

