# 三维等价与周期图复核

【已直接核查】按序列长度的 16 个固定等分位置抽取冻结 Validation。四种排序分别调用原生 SLI2Cry/NequIP，同组 RNG 相同。16/16 组四种原子结构均满足冻结双向 StructureMatcher。全 2,323 组原生求解器输入严格相同，真实重构探针另为覆盖主要长度范围的小样本核对。

| 组 | 序列长度 | 四臂状态 | 原序和四视图匹配 |
| --- | --- | --- | --- |
| cif_1668 | 30 | ['FULL_ENDPOINT', 'FULL_ENDPOINT', 'FULL_ENDPOINT', 'FULL_ENDPOINT'] | [True, True, True, True] |
| cif_1835 | 56 | ['FULL_ENDPOINT', 'FULL_ENDPOINT', 'FULL_ENDPOINT', 'FULL_ENDPOINT'] | [True, True, True, True] |
| cif_0332 | 71 | ['FULL_ENDPOINT', 'FULL_ENDPOINT', 'FULL_ENDPOINT', 'FULL_ENDPOINT'] | [True, True, True, True] |
| cif_0906 | 92 | ['FULL_ENDPOINT', 'FULL_ENDPOINT', 'FULL_ENDPOINT', 'FULL_ENDPOINT'] | [True, True, True, True] |
| cif_2282 | 102 | ['FULL_ENDPOINT', 'FULL_ENDPOINT', 'FULL_ENDPOINT', 'FULL_ENDPOINT'] | [True, True, True, True] |
| cif_1745 | 104 | ['FULL_ENDPOINT', 'FULL_ENDPOINT', 'FULL_ENDPOINT', 'FULL_ENDPOINT'] | [True, True, True, True] |
| cif_1214 | 111 | ['FULL_ENDPOINT', 'FULL_ENDPOINT', 'FULL_ENDPOINT', 'FULL_ENDPOINT'] | [True, True, True, True] |
| cif_0586 | 127 | ['FULL_ENDPOINT', 'FULL_ENDPOINT', 'FULL_ENDPOINT', 'FULL_ENDPOINT'] | [True, True, True, True] |
| cif_1017 | 134 | ['FULL_ENDPOINT', 'FULL_ENDPOINT', 'FULL_ENDPOINT', 'FULL_ENDPOINT'] | [True, True, True, True] |
| cif_1789 | 138 | ['FULL_ENDPOINT', 'FULL_ENDPOINT', 'FULL_ENDPOINT', 'FULL_ENDPOINT'] | [True, True, True, True] |
| cif_1815 | 160 | ['FULL_ENDPOINT', 'FULL_ENDPOINT', 'FULL_ENDPOINT', 'FULL_ENDPOINT'] | [True, True, True, True] |
| cif_0416 | 176 | ['FULL_ENDPOINT', 'FULL_ENDPOINT', 'FULL_ENDPOINT', 'FULL_ENDPOINT'] | [True, True, True, True] |
| cif_1814 | 192 | ['FULL_ENDPOINT', 'FULL_ENDPOINT', 'FULL_ENDPOINT', 'FULL_ENDPOINT'] | [True, True, True, True] |
| cif_0923 | 224 | ['FULL_ENDPOINT', 'FULL_ENDPOINT', 'FULL_ENDPOINT', 'FULL_ENDPOINT'] | [True, True, True, True] |
| cif_0277 | 262 | ['FULL_ENDPOINT', 'FULL_ENDPOINT', 'FULL_ENDPOINT', 'FULL_ENDPOINT'] | [True, True, True, True] |
| cif_0605 | 382 | ['FULL_ENDPOINT', 'FULL_ENDPOINT', 'FULL_ENDPOINT', 'FULL_ENDPOINT'] | [True, True, True, True] |

生成端点比较先按约分组成，以固定双向 StructureMatcher 按序重建代表。周期图使用 P10 的固定商胞带标签电压等价，区分重编号、边方向、节点平移与晶格基，候选 Hash 只定位，精确验证之后才合并。保留图库可判定覆盖和不确定项，三维主指标继续只用固定结构匹配。

[native_cif_equivalence_fixtures.json](../metrics/native_cif_equivalence_fixtures.json) · [原生端点](../reconstruction/equivalence_val) · [match66.py](../src/match66.py)
