# P99-E 合法端点排序

## 表三 同组 V 端点，N=15,788 / 臂

| 读出 | α 标签 | Top‑1 | Top‑3 | Top‑5 | Top‑10 | MRR | Conditional NLL (nats) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MLE 词表 | 0 | 53.15% | 76.26% | 87.66% | 98.46% | 0.6740 | 1.2848 |
| K2 词表 | 0 | 52.26% | 75.12% | 87.02% | 98.43% | 0.6665 | 1.3154 |
| PRA-MLE 词表 | 0 | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | 1.3241 |
| PRA-MLE 指针 | 1 | 21.19% | 48.50% | 68.73% | 93.79% | 0.4137 | 2.8417 |
| PRA-K2 词表 | 0 | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | 1.3511 |
| PRA-K2 指针 | 1 | 20.41% | 48.73% | 68.61% | 93.80% | 0.4092 | 2.8516 |
| Fixed-Mass Mix | 0.25 | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE |
| Fixed-Mass Mix | 0.5 | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE |
| Fixed-Mass Mix | 0.75 | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE |

【已直接核查】这里的 0/1 标记已存原词表或裸指针的读出，在固定质量反事实实验之前就存在。MLE/K2 的条件排名为冻结 L=A 位置的词表实际真值排名。PRA 的词表真值条件概率能复算，但 PRA 原词表其他候选概率及排名缺失。没有从融合排名冒充词表排名。Original PRA 仅保留原始全词表 Top‑1 和历史 C2 读出 Top‑1 记录，不追加 Top‑k。

| Seed | 臂 | 角色 | 配对位置 | 原词表 NLL | 原裸指针 NLL | 差（Pointer−Vocab） |
| --- | --- | --- | --- | --- | --- | --- |
| 9301 | PRA-MLE | U | 2994 | 0.0929 | 2.2430 | +2.1500 |
| 9301 | PRA-MLE | V | 5199 | 1.2785 | 2.8036 | +1.5252 |
| 9301 | PRA-K2 | U | 2994 | 0.1049 | 1.5968 | +1.4918 |
| 9301 | PRA-K2 | V | 5199 | 1.3076 | 2.8313 | +1.5237 |
| 9302 | PRA-MLE | U | 3063 | 0.0970 | 2.3410 | +2.2440 |
| 9302 | PRA-MLE | V | 5271 | 1.3080 | 2.8589 | +1.5508 |
| 9302 | PRA-K2 | U | 3063 | 0.1127 | 1.6130 | +1.5003 |
| 9302 | PRA-K2 | V | 5271 | 1.3503 | 2.9807 | +1.6304 |
| 9303 | PRA-MLE | U | 3017 | 0.0871 | 2.2118 | +2.1247 |
| 9303 | PRA-MLE | V | 5318 | 1.3845 | 2.8619 | +1.4774 |
| 9303 | PRA-K2 | U | 3017 | 0.0981 | 1.6289 | +1.5308 |
| 9303 | PRA-K2 | V | 5318 | 1.3946 | 2.7436 | +1.3490 |

【由数据推断】在相同位置、相同 PRA 权重下，裸指针 V 条件 NLL 约 2.84–2.85，词表约 1.32–1.35，每 Seed 都更差。可识别的 U 的差也同向。这是对 Pointer-Only 的反证线索。单个专家的 NLL 较差不能数学推出所有凸组合都更差，亦不能从缺失的合法词表竞争概率推断 Top‑k。

[端点 CSV](P99_endpoint_ranking_results.csv) · [敏感性状态](P99_alpha_sensitivity.csv)
