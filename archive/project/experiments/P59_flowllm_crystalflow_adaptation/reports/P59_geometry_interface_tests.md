# 从 SLICES 到几何流的 CPU 接口

【已直接核查】接口最低字段为有序 Z、规范化边、整数 image、节点规约、初始与参考晶格/分数坐标、图证书状态。61 条用官方解析并执行真实 GFN-FF 几何链，输出 SHA、单行失败和回放种子留存。39 个严格样本支持张量构造，证书搜索限额和非等价图都有明确失败出口。Pymatgen StructureMatcher 统一 ltol=.2、stol=.3、angle_tol=5°、primitive_cell=True、scale=True、attempt_supercell=False，双向对称检查。匹配用于报告几何近似等价，独立的精确整数电压证书判断图。

【无法核查】作者权重没有固定电压图入口，P59 没有把 39 个预处理输出接入一个已训练的图条件几何网络。真实几何路径的保持率也未达到连续保证。

[SLI2Cry 接口](../cpu_tests/pair_audit.py) · [数值测试](../cpu_tests/test_math.py) · [图保持反例](P59_topology_preservation.md)
