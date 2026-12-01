# P42 同组成形成能与残差可辨识性

**最终选择 P43-D，只做数据扩展与标签核查。** 当前数据上的组成残差生成 STOP。P42 仅 CPU，实际 **0 GPU·h**，零新生成、零 MatterGPT 前向、零神经网络训练。

| 检查 | 已取得的证据 |
|---|---|
| 同组成独立晶体 | 1,847 Train 结构，1,819 种组成，27 组有两个以上独立结构。仅 Cu₃OF₅ 有三个 |
| 形成能快照差异 | 27 组极差中位数 0.0131 eV/atom，95% CI [0.0046,0.0208]。29 对同源，0 对核实同计算协议 |
| 未见组成 A | 纯组成 OOF R² 0.9218 [0.9107,0.9312]。同两段框架加完整结构特征，MAE 比粗控制升 0.0059 [0.0021,0.0099] eV/atom |
| 已知组成 B | 55 个结构、27 个组成。R_all MAE 0.1030，对照 B_peer 0.0179，配对差 +0.0851 [0.0499,0.1299] eV/atom |
| 有符号组内排序 | A 全 27 组区间跨随机水平。B 的成对同折只覆盖一个独立组成，不能估计跨组成区间 |
| 论文 | 可写组成捷径、样本外残差及数据门的探索性阴性结果。当前还没有支持生成机制成为第二核心算法的证据 |

## 交付

- [来源与身份](reports/P42_data_provenance_audit.md) · [组成覆盖](reports/P42_same_composition_statistics.md) · [组内能量差](reports/P42_within_composition_energy_analysis.md) · [分布图 PDF](figures/composition_energy.pdf)
- [组成基线](reports/P42_composition_baseline.md) · [残差估计](reports/P42_residual_identifiability.md) · [结构特征消融](reports/P42_structure_residual_probe.md)
- [已知/未知组成任务](reports/P42_inverse_generation_task_definition.md) · [正式算法门](reports/P42_algorithm_proposals.md) · [15 个概念候选](reports/P42_top_candidates.md) · [文献去重](reports/P42_novelty_audit.md)
- [P43-D 数据门](reports/P42_P43_execution_plan.md) · [最终判定与 14 问](reports/P42_decision.md) · [实验汇总 CSV](reports/P42_experiment_summary.csv)
- [冻结数据身份](data/frozen_sources_sha.json) · [逐行属性来源](data/property_provenance_manifest.csv) · [OOF 预测](data/oof_predictions.csv) · [残差数据](data/residual_dataset.csv) · [组模型全指标](data/model_results.json)
- [预设合同](config/prereg.md) · [预注册 SHA](config/PREREG_SHA256) · [脚本](src/) · [校验](SHA256SUMS)

图表同时保存可编辑 PDF、SVG 与 600 dpi TIFF，由同一份组清单生成。查重、组级重抽和两层模型各自保存记录。冻结 Test、旧 Alex、原权重和 C0/C2 保留原有状态。
