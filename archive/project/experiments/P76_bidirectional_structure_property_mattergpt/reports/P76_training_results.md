# 正式训练结果

【已直接核查】 P76-A 判定 STOP。训练账本零步，新增训练 Checkpoint 为 0。下表的缺值表示无实测数据。

| 臂 | 正式状态 | Gen Loss / 验证 NLL | Property MAE | GPU·h |
|---|---|---|---|---:|
| A1 MLE | A 门阻塞 | — | — | 0 |
| A2 K2 Parallel MTP | A 门阻塞 | — | — | 0 |
| A3 BSP | A 门阻塞 | — | — | 0 |
| A3 Shuffled | 基础 A3 未放行 | — | — | 0 |
| A4 Matching | 兼容同组成难负例条件未满足 | — | — | 0 |

本次 16 项 CPU 工程核验用于接口与泄漏检查。冷启动、迭代耗时、验证 NLL、早停和等时性能需正式 benchmark 后填列。无 GPU 训练样本可用于等计算预算比较。
