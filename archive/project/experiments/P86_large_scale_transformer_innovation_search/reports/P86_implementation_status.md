# 实现与执行状态

| 方法 | 机制组 | 训练状态 | 物理卡 | 主模型更新 | 辅助预热 | 60秒 | 120秒 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MLE | control | TRAINED | 0 | 2000 | 0 | True | True |
| K2 | control | TRAINED | 6 | 2000 | 0 | True | True |
| DepthAttention | value routing | TRAINED | 0 | 2000 | 0 | True | True |
| M3Former | layer routing | TRAINED | 6 | 2000 | 0 | True | True |
| DCA | layer routing | TRAINED | 0 | 2000 | 0 | True | True |
| mHC | residual streams | TRAINED | 6 | 2000 | 0 | True | True |
| HiRes | residual streams | TRAINED | 0 | 2000 | 0 | True | True |
| VWN | residual streams | TRAINED | 6 | 2000 | 0 | True | True |
| AttnRes | layer routing | TRAINED | 0 | 2000 | 0 | True | True |
| SATFormer | value routing | TRAINED | 6 | 2000 | 0 | True | True |
| Differential | attention contrast | TRAINED | 0 | 2000 | 0 | True | True |
| AdaMTP | future token supervision | TRAINED | 6 | 1950 | 50 | True | True |
| MTPCurriculumForward | future token supervision | TRAINED | 0 | 2000 | 0 | True | True |
| MTPCurriculumReverse | future token supervision | TRAINED | 6 | 2000 | 0 | True | True |
| FSP | future token supervision | TRAINED | 0 | 2000 | 0 | True | True |
| MBF | temporal mixing | TRAINED | 6 | 2000 | 0 | True | True |
| DyT | pointwise operator | TRAINED | 0 | 2000 | 0 | True | True |
| xIELU | pointwise operator | TRAINED | 6 | 2000 | 0 | True | True |
| Engram | associative memory | TRAINED | 0 | 2000 | 0 | True | True |
| HyperConnections | residual streams | TRAINED | 6 | 2000 | 0 | True | True |
| MegaEMA | temporal mixing | TRAINED | 0 | 2000 | 0 | True | True |
| SquaredReLU | pointwise operator | TRAINED | 6 | 2000 | 0 | True | True |

MuToR 引用 P50/P51 已有同机制结果。B15 的自适应预测跨度依赖第一轮结果，本轮未启动。各候选共享冻结输入，Checkpoint 及工程失败单独保存。
