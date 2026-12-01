# 六类状态及证据

| 状态 | 含义 | 本轮测试 |
| --- | --- | --- |
| UNIQUE_RECONSTRUCTION | 给定充分硬观测的唯一坐标，或旧回调单一结果 | 带组件锚合成／历史透传 |
| PARAMETERIZED_RECONSTRUCTION | 可表示的欠约束仿射族，无唯一 CIF | 145 多分量历史 |
| UNDERDETERMINED | 图或标准中间端点不能证明完整几何 | 图-only 连通／EOS 标准阶段 |
| INCONSISTENT_CONSTRAINTS | 观测残差或固定晶胞域冲突 | 矛盾晶胞，另 GFN-FF 同槽冲突 |
| NUMERICAL_FAILURE | 求解失败或旧数值接口错误，超时另记 | 输入允许的故障注入和旧接口 |
| UNSUPPORTED_INPUT | 原生图拒绝或形状、类型超合同 | 44 原生拒绝／非法对象 |

【已直接核查】合成坐标仅从已知显式观测求解。所有失败分支的输出都没有假造 CIF。可辨识性与实验合理性为两种独立判定。
