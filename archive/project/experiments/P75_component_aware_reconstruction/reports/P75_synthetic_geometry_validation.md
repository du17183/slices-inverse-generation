# 受控坐标与唯一性校验

【已直接核查】使用既存及 CPU 合成夹具，保留真坐标、真晶胞、原边和组件映射。对每个接受图分别检验无观测、边笛卡尔位移、边加每组件锚、边加晶胞、部分边位移。已知真值必须落在实际零空间族，给足锚后 CIF 做周期坐标往返。对同一图的平移／晶胞改变，图输入产生相同参数族身份，补齐独立量测后输出不同 CIF。

| 图 | 仅图状态 | 原小夹具阶段数 | 边向量下剩余维数 | 带锚 CIF 真值 RMSD Å |
| --- | --- | --- | --- | --- |
| connected6 | UNDERDETERMINED | 2 | 0 | 0.00e+00 |
| double6 | PARAMETERIZED_RECONSTRUCTION | 0 | 3 | 0.00e+00 |
| triple6 | PARAMETERIZED_RECONSTRUCTION | 0 | 6 | 0.00e+00 |
| same_two_parity | PARAMETERIZED_RECONSTRUCTION | 0 | 3 | 0.00e+00 |
| same_two_rank2 | PARAMETERIZED_RECONSTRUCTION | 0 | 3 | 0.00e+00 |
| connected_index2 | UNSUPPORTED_INPUT | 0 | — | — |
| connected_one_node | UNDERDETERMINED | 2 | 0 | 0.00e+00 |
| complementary_ranks | PARAMETERIZED_RECONSTRUCTION | 不适用 | 3 | 0.00e+00 |
| true_duplicate | PARAMETERIZED_RECONSTRUCTION | 不适用 | 3 | 0.00e+00 |
| double_shifted | PARAMETERIZED_RECONSTRUCTION | 不适用 | 3 | 4.56e-16 |
| double_rescaled_cell | PARAMETERIZED_RECONSTRUCTION | 不适用 | 3 | 0.00e+00 |

受控结论不外推到 145 个缺少这些输入的真实历史图。连通提升指数 2 的原生拒绝在新接口被保留。互相冲突的晶胞观测产生 INCONSISTENT_CONSTRAINTS。

[真值与全部输出](../synthetic_tests/geometry.json)
