# 隔离实现与分派

【已直接核查】ComponentAwareReconstructor 以原 SLICES、图节点顺序和原始边槽为身份，原生图门保留。重构运算的归一边与原始图实例并存，另保留自环、重边和边电压。连通旧路线经显式后端回调收到原始文本和种子，返回原字段；多分量或提供间接几何量测时走新约束接口。

明确返回六类状态。欠约束有完整表示时返回参数族；无足够信息或旧路线只有中间结果时返回 UNDERDETERMINED。输出唯一 CIF 仅限观测给足自由度并经一致性/晶胞门，或连通旧后端返回原来已经定义的单一端点。旧端点的单一表示不构成物理唯一性证明。

| 输入 | 旧后端 | P75 | 无额外真实观测时的状态 |
| --- | --- | --- | --- |
| 单分量连通 | 原路径 | 回调传递原结果 | 旧端点或 UNDERDETERMINED |
| 双分量 | 尺寸不兼容 | 组件内规范与平移参数 | PARAMETERIZED_RECONSTRUCTION |
| 三分量 | 尺寸不兼容 | 组件内规范与平移参数 | PARAMETERIZED_RECONSTRUCTION |
| 多分量特殊电压 | 混合秩输入仍会触发维度或上游异常 | 全图／分量整数秩分别检查 | PARAMETERIZED_RECONSTRUCTION |
| 145 个历史断连图 | 142 维度与 3 个上游域异常 | 145 个保留全部原图的参数族 | PARAMETERIZED_RECONSTRUCTION |

[接口实现](../src/component_reconstructor.py) · [失败状态](P75_failure_state_contract.md)
