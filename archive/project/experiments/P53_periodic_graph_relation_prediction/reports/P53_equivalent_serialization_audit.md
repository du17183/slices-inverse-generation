# 真实多视图与源 CIF

P20 的 2,141 组共 10,705 个正式候选，平均 4.695 个认证视图，95.10% 的组至少两个。P29 核对 10,738 条含锚和补充候选。20,060 对中 11 对通过源 CIF 匹配但彼此未通过，涉及 cif_0308、cif_1081、cif_1478。P53 延续隔离这三个组的替代项以及源 CIF、缺重构、持出碰撞等失败视图。几何认证沿用双向 StructureMatcher 的 ltol=.2、stol=.3、angle_tol=5°。P29/P27 工程子集仅 1,847 训练和 238 验证。P26 的其他 56 个训练组仍在历史范围，未混入。

|划分|晶体|认证替代|唯一节点映射|歧义|无同图表映射|至少一次严格前缀对齐|存在反向边槽的视图|
|---|---|---|---|---|---|---|---|
|train|1847|6904|6904|0|0|187|6878|
|val|238|884|884|0|0|15|879|

全部源 CIF 重新用冻住的 EconNN/原胞流程构图。相对历史 P20 编码参考和冻结锚分别获得 {'MATCH': 2085} 与 {'MATCH': 2085}。逐组确认源 CIF SHA，回映核对元素、方向、三元组和重数。全历史重构状态 {'CERTIFIED_SOURCE_MATCH': 10090, 'SOURCE_MISMATCH': 619, 'RECONSTRUCTION_ERROR': 29}。不同重构可来自同一拓扑图，几何一致性不能只靠图判定。历史重构全部复用。

[全历史及失败视图](../data/historical_view_manifest.csv) · [源 CIF](../data/cif_input_manifest.csv) · [11 对冲突](../../P29_serialization_cfg/data/historical_11_view_pairs.csv) · [真实节点和边槽映射](../data/graphs_and_witnesses.jsonl.gz) · [单视图表](P53_equivalence_statistics.csv)
