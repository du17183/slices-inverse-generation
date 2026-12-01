# 重复和数据泄漏审计

【已直接核查】CIF 文本及 SLICES 精确 SHA 均无重复。按 reduced formula 分桶有 39 对。本轮仅统计保留代表件，原始 P1.5 审计的 43 对还包括 4 对被去重的别名。Test↔Train 同式 7 对、6 个独立 Test 行。同式全遍历中常规 StructureMatcher 无命中（ltol=.20、stol=.30、angle_tol=5°，primitive、尺度归一）。宽松筛查（.25、.40、8° 加超胞尝试）标出 6 对，其中 Train↔Test 是 ZnS 658↔907、Bi 1175↔340、NdAu 2035↔1402。这 3 个测试成员可能属于相近原型。结构匹配在 12 个均匀取出的结构上对原子顺序倒序 12/12 给出等价。 [配对证据](structure_match_pairs.csv) · [测量](leakage_measurements.json)

【已直接核查】Test 里 160/238 与 Train 共享同一匿名化计量比、空间群与 Wyckoff 组合原型代理，24/238 共享精确元素体系。组成/原型交叠表示化学相近性。真正的跨数据库 ID 去重无法核查，源字段没有 ID。原型代理会过合并和拆分。StructureMatcher 限同化学式并用了有容差的结构重叠定义，未证明固定测试集完全无泄漏。

【由数据推断】主结果保留固定 238 行。排除以上 3 件的 235 行敏感性表中，A1 k=16 平均双命中 2.25，PoI 3.25，Pareto 2.00。相较固定主分析 A1 2.50、PoI 3.25，PoI 相对增益在敏感池由 0.75 变为 1.00。这个差异量级说明组成和相近结构可影响结论，敏感性结果不替代主判据。 [逐目标结果](../candidate_search/ranking_results.csv) · [聚合](../candidate_search/aggregated_results.csv)
