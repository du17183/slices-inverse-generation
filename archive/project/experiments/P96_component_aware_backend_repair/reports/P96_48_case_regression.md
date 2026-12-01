# P96 P95 原 48 输入两轮回归

| 输入类别 | 个数 | 修复前 | 修复后（按输入） | CIF SHA一致性 |
| --- | --- | --- | --- | --- |
| 历史成功写出 CIF | 24 | 24 CIF，其中 2 未通过冻结几何 | 22 UNIQUE_CIF、2 GEOMETRY_REJECTED | 24/24 两轮均等于历史 |
| 历史重构失败 | 24 | 24 RECONSTRUCTION_FAIL | 16 PARAMETERIZED_FAMILY、8 NUMERIC_FAILURE | 均无唯一 CIF，两次状态一致 |

【已直接核查】48 个输入×2。每个样本的终态、解析证书和可比较字节输出一致。24 条曾写出 CIF 的输入中，两条在历史上就不合理，按合同保留诊断 CIF。24 条失败中，8 条为原生整数格基搜索无结果，它们的失败已从 NoneType 转成显式状态。

原几何合同使用 strategy 4、econnn、原 L-BFGS-B、OAM-S/BFGS、冻结合理性阈值和原随机种子。与 P95 相同，未运行独立 OAM-L 单点。BFGS 步数上限下返回终态与严格力收敛是两个记录。历史合理性契约不混用。

[入选名单](../manifests/P96_48_regression_manifest.csv) · [96 条实际收据](P96_48_case_regression.csv)
