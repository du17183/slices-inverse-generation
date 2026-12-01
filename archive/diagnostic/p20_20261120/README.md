# SLICES P2.0｜周期图语义与几何多解性

**同胞提图一致。重建图的失配在 S0 已出现。** 原生编码器与直接 EconNN 提图 290/290 一致。生成样本在 100 个归档 S0 分配中仅 11 个恢复完整输入图。同时，策略 4 对绝对值大于 1 的镜像分量会独立丢失信息。

**自然 GZS 重复组 0。固定完整晶格的构造反例 3。** 真实 CIF 确认两组同裸图同组成的不同几何，空间群能区分两组。构造的三组证书进一步给出同图、组成、SG、Wyckoff、晶格和体积时仍不同的坐标。真实重复组缺口阻塞概率学习和确定性轨道学习准入。下一步优先检验源图可实现性。

- [最终决策与 10 项逐条回答](reports/P20_final_research_decision.md)
- [A 周期图语义](reports/P20A_graph_semantics.md) · [提图表](results/p20/graph_extraction_comparison.csv) · [边映射证书](results/p20/periodic_edge_mapping.csv) · [几何与图原始记录](results/p20/graph_records.jsonl)
- [B 真实几何分组](reports/P20B_geometry_identifiability.md) · [周期图划分](results/p20/periodic_graph_groups.csv) · [几何多重度](results/p20/geometry_multiplicity.csv) · [轨道多重度](results/p20/orbit_multiplicity.csv) · [全部输入 CIF 与 SHA](results/p20/source_cifs.jsonl.gz)
- [C 条件充分性](reports/P20C_condition_sufficiency.md) · [条件组合](results/p20/condition_sufficiency.csv) · [真实与构造的 CIF、图证书](results/p20/multimodal_geometry_examples/)
- [公开来源补充方案](reports/P20_external_data_plan.md) · [可复现入口](configs/reproduce.md) · [本轮交付校验](logs/verify_delivery_final.log) · [既有归档校验](logs/previous_archive_verify.log) · [完整 SHA256 清单](FILES_SHA256SUMS)

compute-2 CPU 执行。未经物理验证的反例只用于几何可辨识性。归档保存全部未判定和技术失败，原始历史 SHA 已复核。
