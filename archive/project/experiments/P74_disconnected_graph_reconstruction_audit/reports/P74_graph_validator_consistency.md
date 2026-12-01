# 四层图合同

| 层 | 实际约束 | 44 图状态 |
| --- | --- | --- |
| Token mask | 词法、连续端点索引、闭合预算、全覆盖 EOS | 44 通过 |
| Parser | 分段、元素、方向和整数像标签 | 44 通过 |
| Native graph validation | 循环和周期支撑等 | 44 拒绝 |
| Reconstruction | 矩阵及嵌入还需匹配后端域 | 历史没有运行 |

【CPU合成实验验证】本轮对 44 个图实际测试反序重新编号、边重排、反边取负、同步置换晶胞轴、组合变换共 220 个等价视图。转换还原后逐一核对带多重边的规范袋，原生首拒绝分支无变化。C2 不覆盖原生图门属于原设计的机制边界。

[原 C2](../../P30_constrained_curriculum/src/mask30.py) · [原生图规则](../../../repositories/SLICES-v4.0.2/src/slices/core.py#L471)
