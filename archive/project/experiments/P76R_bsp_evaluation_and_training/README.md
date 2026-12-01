# P76-R 独立形成能评价与 BSP Pilot

**EVALUATION_BLOCKED — BSP NOT EXPERIMENTALLY TESTED**

本轮修复了独立数据和已知结构暴露的缺口。D1 共 320 个 WBM 结构，D3 共 60 个固定组成组，ALIGNN 官方 69,239 个结构全部对账。采用固定 GGA/PBE、MP2020 校正、公开元素参考和最终 DFT 几何。旧 15 个标签冲突均做了结构比对，个别任务根因仍 UNKNOWN。

| 预注册主门 | 官方 ALIGNN 结果 |
|---|---|
| D1 MAE（≤0.175 eV/atom） | 0.0909 |
| D1 主窗口 Precision（≥80%） | **71/89=79.78%，FAIL** |
| D1 Recall（≥80%） | 83.53% |
| D3 同组成排序 | 76.67%，95% CI [66.10%, 86.11%] |

执行 A–C 及主对照，训练、生成、机制阶段 NOT RUN。0 GPU·h、0 更新、0 新生成请求。历史 C2 和 P76 产物保持冻结状态，原 P76 96 个文件逐个核验。主门未放宽，也未按结果挑其他窗口。

[标签溯源](reports/P76R_label_provenance.md) · [结构隔离](reports/P76R_data_leakage_audit.md) · [正式评价](reports/P76R_evaluator_validation.md) · [准入](reports/P76R_admission_decision.md) · [最终裁决与 16 项回答](reports/P76R_final_decision.md) · [结果表](reports/P76R_experiment_summary.csv)

[训练合同](reports/P76R_training_protocol.md) · [训练状态](reports/P76R_training_results.md) · [逆向生成状态](reports/P76R_inverse_generation_results.md) · [机制状态](reports/P76R_mechanism_analysis.md) · [数据与脚本封存](manifests/sealed_evaluators_and_split.sha256) · [SHA256](SHA256SUMS)
