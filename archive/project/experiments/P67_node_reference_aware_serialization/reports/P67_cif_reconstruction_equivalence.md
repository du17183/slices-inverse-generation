# 238 个冻结 Validation 组的真实 CIF 回环

原序、NRLS 各 238 次。统一 NequIP S/L、原生 SLI2Cry 重构流程、同组 RNG、28 独立工作进程、单结构 90 秒。用实际保存的 CIF 跑冻结双向 StructureMatcher。周期图证书和 CIF 几何一致性单独判定。

| 结果 | 组数 |
| --- | --- |
| MATCH | 230 |
| DIFFERENT | 6 |
| BOTH_FAILED | 0 |
| ONE_FAILED | 2 |
| MATCH_ERROR | 0 |
共同成功的 236 组，体积/原子比 B5/B0 的范围为 0.9180 至 1.5921。双向几何匹配的 230 组有 CIF 路径、体积比、RMS 和 SHA。未匹配、失败、超时全部如下。

| 组 | 证据 | 原序状态 | NRLS 状态 | 组成一致 | 体积/原子比 |
| --- | --- | --- | --- | --- | --- |
| cif_0660 | ONE_FAILED | FULL_ENDPOINT | RECONSTRUCTION_FAIL |  | — |
| cif_1057 | DIFFERENT | FULL_ENDPOINT | FULL_ENDPOINT | True | 0.9682 |
| cif_1289 | DIFFERENT | FULL_ENDPOINT | FULL_ENDPOINT | True | 0.9180 |
| cif_1533 | DIFFERENT | FULL_ENDPOINT | FULL_ENDPOINT | True | 1.5921 |
| cif_1848 | DIFFERENT | FULL_ENDPOINT | FULL_ENDPOINT | True | 1.0301 |
| cif_1927 | DIFFERENT | FULL_ENDPOINT | FULL_ENDPOINT | True | 1.0180 |
| cif_1936 | DIFFERENT | FULL_ENDPOINT | FULL_ENDPOINT | True | 0.9800 |
| cif_2161 | ONE_FAILED | FULL_ENDPOINT | RECONSTRUCTION_FAIL |  | — |
两条单侧失败均在 NRLS 的晶格度量张量计算处出现同一 TypeError。逐组 traceback 表明出现 NoneType 与 float 的乘法错误。当前只定位到计算位置，具体晶格基为何缺失尚未单独验证。共同成功但几何不匹配的六组保持组成一致。 [晶格度量源码](../../../repositories/SLICES-v4.0.2/src/slices/tobascco_net.py#L706) · [cif_0660 异常](../reconstruction/validation/cif_0660/B5/outcome.json) · [cif_2161 异常](../reconstruction/validation/cif_2161/B5/outcome.json)

[cif_validation.csv](../metrics/cif_validation.csv) · [原始和 NRLS CIF、JSON、日志](../reconstruction/validation)
