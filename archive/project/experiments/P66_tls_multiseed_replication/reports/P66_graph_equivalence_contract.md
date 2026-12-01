# 图语义与重构输入

【已直接核查】节点声明、晶系前缀、BOS/EOS、边方向、平移标签、自环、重复及平行边逐结构验证。P43 可往返解析。原始 CIF 的化学计量和固定节点声明一致。原生 from_SLICES(strategy=4,fix_duplicate_edge=True) 对四种顺序得到同一有序元素、空间群及标准化电压数组。后续 SLI2Cry 几何求解读取这一相同输入。

[逐条证书](../serialization/) · [原生解析调用](../src/freeze66.py) · [实际 CIF 探针](P66_structure_equivalence.md)
