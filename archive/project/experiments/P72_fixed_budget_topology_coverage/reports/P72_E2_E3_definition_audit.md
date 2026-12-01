# E2 周期图与 E3 三维认证

【已直接核查】E2 沿 P71 的固定商胞、带元素标签周期电压多重图。边反向时整数电压取反。 匹配保留多重边和自环，比较节点重编号、边重排、switching 和 GL(3,Z) 整数基变换等价的证书。同图哈希用于分桶，最终依精确周期电压验证。

E3 为约分式过滤后的双向 StructureMatcher，ltol=.20、stol=.30、angle_tol=5、primitive_cell=True、scale=True、attempt_supercell=False。使用 P71 同一贪心代表顺序，原胞约简可识别其支持范围内的超胞。固定商胞 E2 不跨不同节点数认同超胞。未决超时状态单列。

自然证书表保留 464 条显式 E2 比较、792 条 E3 比较。自然输出 E3 未决比较 0 对，双向不一致 0 对。原生全重复边与归一视角在结果中单列，结构别名依旧保留。

[历史认证实现](../../P71_composition_topology_geometry_diagnosis/src/geometry71.py) · [E2 证书](../periodic_graph/P71_natural_E2_certificates.json.gz) · [E3 证书](../structure_identity/P71_natural_E3_certificates.json.gz)
