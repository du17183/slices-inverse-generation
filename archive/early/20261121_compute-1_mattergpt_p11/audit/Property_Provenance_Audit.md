# 属性来源与历史计算审计

| 级别 | 证据 | 生成队列覆盖 |
|---|---|---:|
| L0 | 缺字段或计算链不完整 | 所有生成请求的独立 DFT 形成能、带隙、E-hull |
| L1 | JARVIS ALIGNN 带隙预测；P9 组成模型另有两项点值 | 各 373 条 Legacy 终态记录 |
| L2 | NequIP-S 弛豫、L 单点的终态总能减旧元素参考 | 3,832 条终态形成能 |
| L3 | 生成构型与可追踪的收敛 DFT 任务匹配，设置及属性定义清楚 | 0 |
| L4 | 相态、实验条件和性质含义可追踪的直接测量 | 0 |

【已直接核查】恢复 **2,502 个**不重复的物理 NequIP 解码收据，含逻辑阶段时间和部分失败。另有 **373 条**旧 ALIGNN 预测与 **373 条** P9 组成预测记录。请求对收据多对一，不能把行数当独立计算。旧元素参考只支持历史代理口径。形成能的差值不替代 Energy Above Hull，ALIGNN 和 P9 的电子带隙属于预测层。 [计算台账](Historical_Calculation_Records.csv) · [P10 收据](../../20261121_compute-1_mattergpt_p10/replay/physical_stage_costs.csv) · [旧形成能计算](../../../slices_baseline_diagnostic_20261120/scripts/decode_candidates.py#L196)

【已直接核查】本地公开参考使用 MatterGen 发布的 reference_MP2020correction.gz，解压 LMDB 后只读按化学式查。保存每个命中条目的结构摘要、原始记录 SHA、数据库 ID、task ID、POTCAR 元数据、run_type、归档总能与修正。219 个候选–快照匹配行均有总能、task ID、赝势元数据；其中 GGA 217、GGA+U 2，显式计算收敛字段和带隙均为 0。能量是数据库已收录结构的能量，无原始 SCF、几何迭代与带隙文件。即使能对上同相，也没有把这些总能用作当前 MLIP 构型独立形成能。 [快照匹配](Public_Snapshot_Matches.csv) · [快照 SHA](reference_archive.sha256) · [发布说明](https://github.com/microsoft/mattergen#data-release) · [MP 能量混合规范](https://docs.materialsproject.org/methodology/materials-methodology/thermodynamic-stability/thermodynamic-stability/anion-and-gga-gga%2Bu-mixing)

【已直接核查】官方分发 CIF JSON 有 2,383 行，原始 mini CSV 有 2,573 行，含 mp-* ID、带隙、形成能和凸包距离。第一轮按 CIF 字节查询为 0，源文件经过不同的 CIF 序列化。改为先用固定双标签在原表检索候选，再要求同化学组成及双向、无缩放的晶体匹配，成功给原 CIF JSON 的 **2,383/2,383** 行补上唯一 MP ID。保留了按字节失败的原记录。由此恢复 28 个生成 CIF 与 mini 的匹配线索，但无独立原始 DFT 任务和同位点验证，因此它们只能当公开材料参考。P9 关于生成候选缺 L3 的结论保持成立。 [mini 血缘](Native_Mini_Lineage.csv) · [参考记录](Reference_Calculation_Records.csv)

【已直接核查】名称搜索在实验、材料项目、缓存与论文资料扫描范围内未找到候选关联的 VASP、QE、CP2K 原始输出或赝势。只命中两份 Alexandria 公开存量样本，Re₂SiSb 与 Ac 在 2,425 份候选中连化学式都无对应。另查了 Alexandria、OQMD、NOMAD 和 MP 正式接口与论文公开归档，完整在线数据库未分页抓取。未找到 OQMD/NOMAD 本地结构或 DFT 文件资产，没有用这些库的缺失记录推断新颖性。 [扫描目录](searched_calculation_roots.txt) · [命中文件](Named_Calculation_File_Audit.csv) · [Alexandria](https://alexandria.icams.rub.de/pbe/) · [OQMD](https://www.oqmd.org/optimade/) · [NOMAD](https://docs.nomad-lab.eu/develop/reference/api.html) · [MatterGPT 作者归档](https://zenodo.org/records/16879675)
