# 各配对结局中的失败阶段

| 配对结局 | C0首停 | C2首停 | 请求 |
| --- | --- | --- | --- |
| BOTH_FAILED | S1 | S5 | 7 |
| BOTH_FAILED | S2 | S1 | 1 |
| BOTH_FAILED | S2 | S4 | 4 |
| BOTH_FAILED | S2 | S5 | 20 |
| BOTH_FAILED | S2 | S6 | 1 |
| BOTH_FAILED | S4 | S1 | 33 |
| BOTH_FAILED | S4 | S4 | 40 |
| BOTH_FAILED | S4 | S5 | 129 |
| BOTH_FAILED | S4 | S6 | 9 |
| BOTH_FAILED | S4 | S7 | 2 |
| BOTH_FAILED | S5 | S5 | 4 |
| BOTH_FAILED | S7 | S7 | 1 |
| BOTH_OK | PASS | PASS | 498 |
| C0_ONLY | PASS | S5 | 1 |
| C0_ONLY | PASS | S6 | 1 |
| C2_ONLY | S1 | PASS | 8 |
| C2_ONLY | S2 | PASS | 58 |
| C2_ONLY | S4 | PASS | 682 |
| C2_ONLY | S7 | PASS | 1 |

【已直接核查】共同失败和两种独占成功均以 Request ID 配对，没有按参考晶体或相似性重新配对。两臂 1,500 个自然请求保持分母。

[逐对样本](../paired_analysis/pairs.csv)
