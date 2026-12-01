# P42 同组成多结构的数据规模

【已直接核查】Train 1,847 条，经 P26 双向 StructureMatcher 核对后保留 1,847 个独立晶体，组成 1,819 种。重复组成只占 **27/1,819 = 1.48%**，按组成重抽 95% 区间 **[0.93%, 2.03%]**。1,792 种只含一个晶体，26 种各两个，唯一的三成员组为 Cu₃OF₅。Train 日期、核查范围与新 ID 都来自冻结快照的可复验台账。

| 范围 | 独立结构 | 组成 | ≥2 独立结构组 | ≥3 独立结构组 | 重复组成结构数 | 多结构且标签可追溯组 | 多结构同源组 | 多结构同协议已核实组 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 1847 | 1819 | 27 | 1 | 55 | 27 | 27 | 0 |
| validation | 238 | 238 | 0 | 0 | 0 | 0 | 0 | 0 |
| train_plus_validation | 2085 | 2055 | 29 | 1 | 59 | 29 | 29 | 0 |

Train 与原 Validation 交集只有 2 种组成，各由 1 条独立 Validation 记录构成。Validation 自身每个组成仅一例，无法给同组 paired ordering。Train+Validation 合计 31 个候选同组成对均双向不匹配，未发现等价重复、源数值冲突或同结构形成能冲突。当前 31 对在冻结 StructureMatcher 容差下区分，结论不扩大到容差外的化学同质性。

| 训练组成的独立结构及标签记录 | 1 | 2 | 3 | ≥4 |
|---|---:|---:|---:|---:|
| 独立晶体数的组频 | 1792 | 26 | 1 | 0 |
| 快照标签记录数的组频 | 1792 | 26 | 1 | 0 |

图中并排给出两种完整分布，另一面板是 27 个重复组的组内形成能极差经验分布。 [分布图 PDF](../figures/composition_energy.pdf) · [图表数据](../figures/composition_distribution_source.csv) · [极差图数据](../figures/energy_range_distribution_source.csv) · [逐组成清单](../data/composition_group_manifest.csv) · [多结构清单](../data/multi_structure_compositions.csv)
