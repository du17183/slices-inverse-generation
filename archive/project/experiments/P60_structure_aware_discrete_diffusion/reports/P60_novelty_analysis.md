# 独立晶体与新颖性

训练来源索引 23,583 个结构，含 AR 谱系 A train 1,903、扩散外部 train 21,680。源 CIF 字节 SHA 均验证，先用约化组成过滤，进入同组成结构比对 240 个，无法解析的参考 0 个。没有查全时把相关候选新颖性标记未知。近似结构匹配用同一双向阈值和稳定原始候选排序建立代表结构类，容差匹配可非传递。

| 臂 | 原生周期图见到变化/等价/无法证明 |
|---|---|
| B3 | DIFFERENT_novelFalse 13, DIFFERENT_novelTrue 300, EQUAL_novelFalse 21, EQUAL_novelTrue 51, UNKNOWN_novelTrue 2 |
| B4 | DIFFERENT_novelFalse 26, DIFFERENT_novelTrue 286, EQUAL_novelFalse 20, EQUAL_novelTrue 52 |
| B5 | DIFFERENT_novelFalse 24, DIFFERENT_novelTrue 282, EQUAL_novelFalse 19, EQUAL_novelTrue 51, UNKNOWN_novelTrue 1 |
| B6 | DIFFERENT_novelFalse 16, DIFFERENT_novelTrue 290, EQUAL_novelFalse 20, EQUAL_novelTrue 54, UNKNOWN_novelFalse 1, UNKNOWN_novelTrue 2 |

P10 周期电压图校验保留节点标签，允许节点置换、整数基变换、switching 和边反向。图不同与 CIF 三维新颖性分别记录。图与匹配算子的共同覆盖有限；绝不把字符串变体直接计为新增晶体。各臂确证新增、共享类和失败样本见下。

[结构类与训练最近命中](../metrics/structure_identity.json) · [图等价逐样本](../metrics/topology_identity.json) · [训练参考资产](../metrics/novelty_reference.json)
