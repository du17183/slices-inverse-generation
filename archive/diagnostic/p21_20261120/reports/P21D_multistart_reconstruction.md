# P2.1-D｜固定周期图、晶格和 Wyckoff 的多初值

**执行门通过，多极小值假设 FAIL（限于当前三例和求解器）。** A-CIF-13 和 A-CIF-19 证明至少存在可恢复的固定胞正控制，均达到 ≥95% 边区间满足且无碰撞。生成队列没有新增恢复，D 的执行依据限于正控制。

三个 P2.0 固定胞构造反例均重新取得同图、元素、SG 双容差、同 Hall 下 Wyckoff、同晶格体积、StructureMatcher 非等价的起点资格。每例用实际对称操作得到轨道坐标位移子空间。两个独立随机种子块各六个起点，一半邻近原锚点，一半邻近另一个反例几何。每一条都经过同样的 GFN-FF 内积目标和固定胞 L-BFGS-B，而后在同一轨道子空间用 OAM-S 精修。OAM-L 对终态单点。每个非等价类用 StructureMatcher 逐对核验，要求势能、全原子 MaxF、同图同 SG/Wyckoff 和收敛。 [准入证据](../results/p21/D_gate.json) · [起点与种子](../results/p21/multistart_initial_conditions.csv) · [运行入口](../src/multistart.py)

| 锚点 | 起点 | 通过全部护栏 | 通过终态的几何等价类 | 两个 seed 块均出现的类 | 通过类 OAM-L 能量范围 eV/atom |
| --- | ---: | ---: | ---: | ---: | --- |
| CIF-0094 | 12 | 12 | 1 | 1 | [−7.709913, −7.709912] |
| CIF-0275 | 12 | 11 | 1 | 1 | [−4.100992, −4.100991] |
| CIF-1482 | 12 | 11 | 1 | 1 | [−5.527823, −5.527823] |

两条失败为 OAM-S L-BFGS-B 线搜索异常，虽末端 MaxF 分别约为 0.00013 和 0.00222 eV/Å，仍按预定规则未通过。各个通过终态最多说明同一约束空间内有一个重复观察到的 MLIP 精修候选。坐标构造多解仍成立，此处没有观察到可重复的多个局部极小值。自然同 GZS 真实重复数据仍不足。没有 DFT 或全维 Hessian 检验。见 [36 个终态及失败](../results/p21/multistart_minima.csv)、[几何比较](../results/p21/minimum_equivalence.csv)、[原始起止结构](../results/p21/multistart_structures/)。
