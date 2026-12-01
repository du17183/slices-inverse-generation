# Winner / Loser 构造与可辨识性

【已直接核查】1116 个合理 Winner、101 个可复核 Loser。每个待采纳负例用不同 RNG 在两个独立 CPU 重构任务重放，101/101 都复现同一类别，异常型还需重现相同实际错误。排除未知错误、未确定的能量/优化问题、语法和 EOS 的旧读出错、跨任务或条件别名等。选择的 33 个周期基底形状失败支持对**该后端**的结构可靠性监督。它们不是具有 DFT 或材料不可实现性标签的样本。

| 分组 | 类别 | 对数 |
| --- | --- | --- |
| 晶系目标 | trigonal | 13 |
| 晶系目标 | monoclinic | 14 |
| 晶系目标 | triclinic | 10 |
| 晶系目标 | orthorhombic | 8 |
| 晶系目标 | hexagonal | 4 |
| 晶系目标 | tetragonal | 7 |
| 来源训练种子 | 44 | 14 |
| 来源训练种子 | 43 | 18 |
| 来源训练种子 | 42 | 24 |
| 生成研究来源 | P30-B | 44 |
| 生成研究来源 | P16 | 6 |
| 生成研究来源 | P30-A | 4 |
| 生成研究来源 | P27@P28 | 2 |
| 失败原因 | TRANSLATION_AXIS_ABSENT | 21 |
| 失败原因 | SLI2CRY_PERIODIC_BASIS_SHAPE | 33 |
| 失败原因 | NATIVE_AXIS_SUPPORT_CHECK | 1 |
| 失败原因 | FROZEN_REASONABLE_GUARD | 1 |

候选对需同生成 Checkpoint、相同目标形成能 −1 eV/atom、同晶系、同源 C2 记录，正文序列长差 ≤24。全局最大基数匹配按约化组成作反复组隔离，二阶代价为长度差和固定 tie-break。得到 56 个唯一可复查对，44 训、12 留出，不含跨组复用。含 EOS 的均长为 161.29/161.32，长度 SMD -0.00036，绝对差中位 6 tokens。同源原模型平均每 token 的 Winner−Loser 分数差 +0.0377 nat，以描述性列保留，未用于打标签。

| 门 | 结果 |
| --- | --- |
| total | 未通过 |
| conditions | 通过 |
| seed_coverage | 通过 |
| max_condition_share | 通过 |
| length_smd | 通过 |
| unique | 通过 |
| validation | 通过 |

[全部配对和两个模型身份的 logp](../data/pairs_scored.json) · [重放及原异常证据](../data/negative_replay.json) · [偏好门机器收据](../data/preference_gate.json)
