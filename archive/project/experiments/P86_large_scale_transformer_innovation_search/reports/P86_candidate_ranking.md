# 单训练 Seed 排名

| 排序 | 方法 | 机制组 | 状态 | 选步结果 | 适用预算 | 是否推荐复验 | 原因 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | AdaMTP | future token supervision | REPLICATION CANDIDATE | 58.50 | selected、clock120 | 是 | 训练后点通过预设实验门。 |
| 2 | SATFormer | value routing | REPLICATION CANDIDATE | 53.50 | selected、clock120 | 是 | 训练后点通过预设实验门。 |
| 3 | MTPCurriculumReverse | future token supervision | REPLICATION CANDIDATE | 52.00 | selected、tokens、clock、clock120 | 否 | 训练后点通过预设实验门。 |
| 4 | MegaEMA | temporal mixing | REPLICATION CANDIDATE | 51.50 | selected、clock120 | 是 | 训练后点通过预设实验门。 |
| 5 | VWN | residual streams | STOP | 51.00 | 无 | 否 | 未同时满足联合产出、结构和 P0 护栏。 |
| 6 | Differential | attention contrast | STOP | 50.50 | 无 | 否 | 未同时满足联合产出、结构和 P0 护栏。 |
| 7 | Engram | associative memory | REPLICATION CANDIDATE | 50.50 | clock | 否 | 训练后点通过预设实验门。 |
| 8 | M3Former | layer routing | REPLICATION CANDIDATE | 50.00 | clock120 | 否 | 训练后点通过预设实验门。 |
| 9 | MBF | temporal mixing | REPLICATION CANDIDATE | 49.00 | clock120 | 否 | 训练后点通过预设实验门。 |
| 10 | DCA | layer routing | STOP | 47.00 | 无 | 否 | 未同时满足联合产出、结构和 P0 护栏。 |
| 11 | SquaredReLU | pointwise operator | REPLICATION CANDIDATE | 47.00 | clock120 | 否 | 训练后点通过预设实验门。 |
| 12 | DepthAttention | value routing | REPLICATION CANDIDATE | 46.00 | clock、clock120 | 否 | 训练后点通过预设实验门。 |
| 13 | HyperConnections | residual streams | STOP | 37.50 | 无 | 否 | 独立开发选择 Step0。等预算训练点单独核算。 |
| 14 | DyT | pointwise operator | REPLICATION CANDIDATE | 37.50 | clock | 否 | 训练后点通过预设实验门。 |
| 15 | MTPCurriculumForward | future token supervision | CONDITIONAL GO | 37.50 | 无 | 否 | 独立开发选择 Step0。等预算训练点单独核算。 |
| 16 | FSP | future token supervision | CONDITIONAL GO | 37.50 | 无 | 否 | 独立开发选择 Step0。等预算训练点单独核算。 |
| 17 | AttnRes | layer routing | STOP | 37.50 | 无 | 否 | 独立开发选择 Step0。等预算训练点单独核算。 |
| 18 | xIELU | pointwise operator | STOP | 37.50 | 无 | 否 | 独立开发选择 Step0。等预算训练点单独核算。 |
| 19 | HiRes | residual streams | REPLICATION CANDIDATE | 37.50 | clock120 | 否 | 训练后点通过预设实验门。 |
| 20 | mHC | residual streams | STOP | 37.50 | 无 | 否 | 独立开发选择 Step0。等预算训练点单独核算。 |

排名依次采用 C2 选步联合、共同库外、P0、等 Token、等时、参数与显存。按机制族最多保留一个进入建议名单。
