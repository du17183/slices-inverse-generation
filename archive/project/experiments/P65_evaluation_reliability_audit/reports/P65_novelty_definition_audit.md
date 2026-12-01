# 字符串、周期图、三维结构的等价与局限

- 【已直接核查】 字符串 SHA 统一空白，保留原字符串身份。另记固定节点顺序下原子标签、周期边方向归一后的边多重集。排序可以吸收部分不同序列化。
- 【已直接核查】 P10 的带色电压图判定分开处理节点置换、边翻转、节点代表整数平移和 GL(3,Z) 晶格变换。对有向 u→v，变换可写成 t′=U t+s_v−s_u；边反向翻转整数向量。WL Hash 只定位候选，然后解节点映射与周期电压一致性。固定商胞、折叠重复边，算法上限无法裁决时保留未知。
- 【已直接核查】 三维主判保持原双向 StructureMatcher，ltol=.2、stol=.3、angle_tol=5°，primitive=True、scale=True、attempt_supercell=False，限制同约分组成。CIF 格基、晶胞镜像、平移和原子置换探针通过 144/144，电压图探针通过 144/144。同一电压图可对应不同三维结构，几何等价也可能对应邻居组图差异。
- 【已直接核查】 图库解析计数 `{'parsed_supervised': 1903, 'parsed_external': 21680}`，生成图结果 `{'E2_NO_MATCH_AMONG_PARSED_SAME_CELL': 12512, 'NOT_PARSED_BY_FROZEN_EVENT_GRAMMAR': 4455, 'E2_MATCH': 1033}`。这个图级口径排除未解析请求和不同商胞表示，未解析不得计作拓扑新颖。

[graph_lookup.csv](../reference_library/graph_lookup.csv) · [证书、SHA 与探针](../reference_library/graph_audit_summary.json) · [P62A_periodic_graph_equivalence.md](../../P62_serialization_marginal_likelihood/reports/P62A_periodic_graph_equivalence.md) · [P30_decoding_novelty_analysis.md](../../P30_constrained_curriculum/reports/P30_decoding_novelty_analysis.md)
