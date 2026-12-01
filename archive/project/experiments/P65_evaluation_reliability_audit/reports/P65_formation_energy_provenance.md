# 形成能标签来源

| 字段 | 可认证内容 |
| --- | --- |
| 数据库、版本 | P26 mini 和 SLICES MP-20 固定 Git 快照，另保留原始 MP 材料 ID、源行、CIF SHA 和已归档形成能标量。外部重复组成来自固定 MP-20 Val/Test。 |
| 原始 source revisions | SLICES MP-20 `fe955afc2f5e782dcdff7ae47781ad3fd2a2b3ce`，v4.0.2 mini `94ef8e079b69c37138159805e3c701b8df87a5d7`。 |
| 每原子归一化与晶胞 | 快照字段为 formation_energy_per_atom 或 formation_energy（归档字段单位 eV/atom），CIF SHA、原子数量和约分组逐行保留。P0 重算除以实际晶胞原子数。 |
| 能量零点 | P0 明确使用封存 chemPotMP.json。快照标签的逐任务元素参考能、修正项未核查。 |
| DFT Task ID、计算程序、泛函、赝势、+U、修正 | 未核查，材料 ID 可定位材料，但任务 ID 与最终计算结构的对应未闭合。 |
| 优化阶段 | 快照 CIF 对应存档标签。P64 是 S 后端生成端点，L 给出代理值。外部与项目快照分开报告，未认证 DFT 方法等同。 |

【已直接核查】 逐条记录来源和 `TASK_METHOD_UNVERIFIED`。P42 曾按 CIF SHA 与材料 ID 对账 2,085 行；其任务级方法闭合数为 0。已按同组成三维等价剔除可识别的结构重复，同行标签跨度仍欠可靠计算任务来源。Alex 带隙旧冲突没有并入本形成能分析。[holdout_admission.csv](../p0_validation/holdout_admission.csv) · [proxy_and_baselines.csv](../p0_validation/proxy_and_baselines.csv) · [P42_data_provenance_audit.md](../../P42_composition_residual_identifiability/reports/P42_data_provenance_audit.md) · [P26_data_provenance.csv](../../P26_dataset_reconstruction/reports/P26_data_provenance.csv)
