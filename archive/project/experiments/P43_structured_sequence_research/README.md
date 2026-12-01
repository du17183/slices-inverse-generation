# P43｜SLICES 结构化序列生成

**GO-B。只建议 P44 对完整事件去噪 D3 做一个训练 Seed 的 Pilot。层次化事件生成本轮停止。** 语法与数据经 CPU 全量核查。D3 在同一 1,141 组的等遮盖评估中，比普通 Token 跨度对照降低恢复 NLL 0.2803 nat（95% CI 0.2634–0.2968），整边 exact 增加 6.15 个百分点（5.58–6.76）。D5 也过 CPU 门，作为同方向的消融。尚无新 Transformer 或自由生成收益，本轮 GPU 使用为零。

| 报告 | 证据 |
| --- | --- |
| [事件表示与数据](reports/P43_event_representation_audit.md) | 2,141 条 A、24,668 条 B 回环，通过 Token 与增量事件合同 |
| [事件统计](reports/P43_event_statistics.md) | 原词元 3,546,122、全局事件 1,526,000 |
| [层次化生成](reports/P43_hierarchical_generation_design.md) | A0–A4、概率等价和停止范围 |
| [结构去噪](reports/P43_grammar_denoising_design.md) | D0–D5 的规则、语义、打包和恢复不唯一 |
| [论文和代码调查](reports/P43_literature_and_open_source_audit.md) | 17 篇论文和 17 个 GitHub 项目，五个近邻设计 |
| [权重核查](reports/P43_checkpoint_compatibility.md) | 原 5,137 万参数，5,705 条因果输入目标测试 |
| [CPU 机制验证](reports/P43_cpu_mechanism_validation.md) | 真前缀、五种共同遮盖、组配对区间、失败证据 |
| [消融及独立性](reports/P43_ablation_and_independence_design.md) | 历史去重，等 Token 及同计算对照 |
| [20 个候选排序](reports/P43_candidate_ranking.md) | 六维分数、权重复用与停止规则 |
| [成本](reports/P43_resource_estimation.md) | 实测与 GPU 假设分别标注 |
| [P44 计划](reports/P43_P44_execution_plan.md) | 六臂、有界 Pilot、固定 C0/C2 与几何护栏 |
| [最终判断](reports/P43_decision.md) | 回答 23 个指定问题 |
| [结果 CSV](reports/P43_experiment_summary.csv) | 全部主对照、点估计、区间、评估单位 |

原请求与已封存的 CPU 合同分别在 [user_protocol](config/user_protocol.md) 与 [prereg](config/prereg.md)。原输入的 SHA 与路径在 [源清单](manifests/source_manifest.csv)。由 [事件清单](manifests/event_manifest.csv) 和 [遮盖清单](manifests/corruption_manifest.csv) 联结逐结构数据。事件和遮盖 gzip JSONL 保存原词 ID、半开跨度、原始答案及组身份，人工负例和序列歧义保存在 [roundtrip_results](processed/roundtrip_results/)。统计脚本和日志均可从 [SHA256SUMS](SHA256SUMS) 校验。

CPU 复现依次 source scripts/env.sh，运行 `$P43_PY scripts/event43.py`、`predict43.py`、`corrupt43.py`、`denoise_probe43.py`、`compat43.py` 与各报告脚本。重跑会更新本目录派生物，封存原副本后方可比文件哈希；gz 头和运行时间会随时间变化。
