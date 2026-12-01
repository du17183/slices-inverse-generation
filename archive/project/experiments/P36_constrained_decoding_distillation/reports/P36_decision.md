# P36 最终判断

**STOP_AFTER_PILOT。** 形成能单训练 seed 42，完整 K0–K4 对照。以 96 请求和 24 验证条件组的配对结果判定。Hard KD FAIL，Soft KD FAIL，替代直接 C2 FAIL。

| 主要比较 | 变化 [组配对 95% CI] |
| --- | ---: |
| K3−K2，C0 合理唯一 | -6.25 [-16.67, +4.17] pp |
| K4−K3，C0 合理唯一 | +1.04 [-11.46, +12.50] pp |
| K4 C0−K0 C2，合理唯一 | -45.83 [-59.38, -32.29] pp |
| K4−K0，真实验证前缀非法质量 | -0.301 [-0.346, -0.259] pp |
| K4−K0，教师验证轨迹非法质量 | -1.404 [-1.867, -0.991] pp |

Hard gate，以 MLE K1 为对照。

| 门禁 | 结果 |
| --- | --- |
| sufficient_unique | FAIL |
| reasonable_positive | FAIL |
| diversity | PASS |
| property_guard | PASS |
| validation_nll | PASS |

Hard gate，以 Positive-only RFT K2 为对照。

| 门禁 | 结果 |
| --- | --- |
| sufficient_unique | FAIL |
| reasonable_positive | FAIL |
| diversity | PASS |
| property_guard | PASS |
| validation_nll | PASS |

Soft gate，以 Hard K3 为结构和成本对照，非法词质量以起点为对照。

| 门禁 | 结果 |
| --- | --- |
| sufficient_unique | FAIL |
| reasonable_positive | FAIL |
| diversity | PASS |
| property_guard | FAIL |
| validation_nll | PASS |
| illegal_probability_reduced_both | PASS |

直接替代 C2 的门。

| 门禁 | 结果 |
| --- | --- |
| noninferiority | FAIL |
| diversity | PASS |
| end_to_end_throughput | FAIL |

## 研究问题

1. 教师样本足够。336 请求得到 328 D1、314 D2 和 14 个可隔离的 D4。两个留出结构等价候选排除。
2. Hard 比 RFT 的合理唯一差为 -6.25 [-16.67, +4.17] pp；对 MLE 和 RFT 的合取门 FAIL。
3. Soft 比 Hard 的合理唯一差为 +1.04 [-11.46, +12.50] pp；门 FAIL。
4. 固定前缀上的概率行为以非法质量和合法内 KL 判断。真实前缀与教师轨迹分开，序列级结构结果独立。
5. K4 非法质量相对 K0 的配对变化见上表。该结果不构成对每条学生生成前缀的零违例保证。
6. K4/C0 合理结构 43/96，K0/C2 87/96。替代门 FAIL。
7. K4/C0 的几何距离为 0.477，K3/C0 为 0.514，K0/C2 为 0.405。同一结构比较口径见多样性报告。
8. 联合臂仅在 Hard 和 Soft 都通过后才解锁，未训练。没有额外收益实测。
9. 置信度对精确参考词正确性有信号，按可靠度加权会压低困难 V 的平均权重，独立 C0 收益未验证。未训练 Adaptive KD。
10. 总持卡 0.07677 GPU·h。严格等训练 GPU 时间对照 FAIL。科学判定依据等 Token 与等更新的 pilot。
11. 采用无 mask 学生替代直接 C2 的合取门 FAIL，吞吐仅针对本轮带审核的相同 harness。
12. 当前证据为单 seed 的约束自蒸馏实验，基线实现、候选隔离和负向或局部迁移结果可归档。独立创新需要持续提高 C0 合理唯一产出并以三 seed 验证。

未启动 43/44 的教师生成或学生训练。数据及评价仅使用工程快照、NequIP 代理和几何规则。当前判定范围限于固定 \(T=1\)、离线 C2 教师前缀、200 次更新和这一验证条件分布。[机器结论](../data/decision.json) · [文献对照](P36_novelty_audit.md) · [冻结门](../config/gates.md)
