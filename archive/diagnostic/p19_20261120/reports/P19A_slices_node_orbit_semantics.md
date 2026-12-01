# P1.9-A｜SLICES 节点、晶胞与原子轨道语义

**PASS 源码与映射审计。** 策略 4 存储编码实际胞里的有序元素块和周期边三元组。一个节点对应这个实际胞的一个站点行。轨道包含多少个站点由对称操作决定。同一轨道上的位点各自可有节点。一个胞的位点重复次数和常规胞 Wyckoff 多重度也可以不同。

1. 结构编码进入 structure2crystal_graph_rep，再调用 _run_with_primitive_fallback。SpacegroupAnalyzer.get_primitive_standard_structure 只在站点数减少且 reduced_formula 相同后替代输入。若胞依赖的编码失败，原输入可作为后备。同站点数时直接沿用原胞及原排序，标准化不是一律执行。节点编号来源为实际传给 EconNN StructureGraph 的站点序号。 [实际源码 core.py:666](../../upstream/src/slices/core.py#L666) · [结构图和属性提取 core.py:893](../../upstream/src/slices/core.py#L893)
2. 像与平移由边的端点顺序和 to_jimage 给出。策略 4 中 +、o、− 分别表示各分量 +1、0、−1，反向边应翻转符号。等价判断必须允许不同胞原点、站点周期镜像和幺模基。GFN-FF 的原子坐标从生成树积累得到，归档坐标和输入串的逐点镜像可以不同。真实边向量应结合已认证的解码 gauge。 [策略 4 读入 core.py:202](../../upstream/src/slices/core.py#L202) · [写入 core.py:403](../../upstream/src/slices/core.py#L403) · [生成树坐标 core.py:1359](../../upstream/src/slices/core.py#L1359)
3. SLICES-PLUS 使用字典把空间群编号转换成可 token 化的编码串，读取时反查整数号。前缀确定空间群类型，给定外部数据库和 Hall 选择可以查标准设定的操作。字符串没有逐结构的 Hall 选择、原点相对变换、晶胞矩阵、原子分数坐标、Wyckoff 字母和站点轨道分配，无法仅凭编号恢复实际编码胞中的旋转平移及站点作用。晶系条件粒度更粗。 [空间群字典与读写 utils_wyckoff.py:64](../../upstream/src/slices/utils_wyckoff.py#L64) · [反查 utils_wyckoff.py:104](../../upstream/src/slices/utils_wyckoff.py#L104)
4. 统一 spglib 2.7.0，0.01 Å、角容差 5°。保存原胞/编码胞映射、标准格变换与原点平移、primitive ID、常规胞同 primitive ID 候选和独立距离核验。原编号与常规胞位点索引分开。标准化可能理想化坐标，字母只在所记录的标准 Hall 标记下解释。比较物理轨道至少需要同胞倍数或图对应的等价分组，不能拿字母表面相等代替。

[固定资产](../configs/input.sha256) · [逐结构映射](../results/p19/orbit_structure_index.csv) · [实际常规胞标准化控制](../results/p19/cell_setting_roundtrip_control.json)
