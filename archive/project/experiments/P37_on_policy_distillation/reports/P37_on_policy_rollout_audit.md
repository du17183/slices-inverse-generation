# P37 学生自身 Rollout 与终止审计

【已直接核查】K4 每次优化前使用当前学生版本的原生 C0。共 200 个更新、1,600 条学生 rollout，配对条件只取 Train。由首个非法动作决定截断，完整序列若约化组成与保留集重合则隔离。首犯 Token 确实按 C0 抽出，作为最后一个监督位置的标签记录。保存的 Prefix Graph State、学生/教师 logit、概率、C2 支持、实际抽到词的 logp 和逐词 JSD 以批 offset 对齐。逐条重放验证没有修复后续，也没有在损坏的前缀上计算 q。[CPU 复算](../data/online_tape_audit.json) · [逐步清单](../runs/K4/probability_manifest.csv) · [采样实现](../src/rollout37.py)

| 量 | 计数 |
| --- | --- |
| 有效监督位置 | 239697 |
| 首次 C2 违例 | 739 |
| 合法 EOS | 861 |
| 空合法集合 | 0 |
| 隔离请求 | 23 |

平均每个已抽取 rollout 149.81 个实际训练位置（隔离按零），高于 16 的预写门。首个违例位置分位数（从 0 计）为 [3.0, 81.5, 151.0, 242.5, 412.0]。所有类型的频次如下，请求自身只计第一次违例。

| 首犯类型 | 次数 |
| --- | --- |
| WRONG_PERIODIC_TOKEN_OR_BUDGET | 26 |
| EARLY_EOS | 422 |
| NODE_OUT_OF_RANGE | 241 |
| WRONG_EDGE_ROLE_OR_BUDGET | 7 |
| VOCABULARY_PHASE_OR_BUDGET | 43 |

GPU 缓存与同前缀完整学生前向最大绝对 logit 误差 2e-05。Teacher 结束状态 SHA 与初值相同，且梯度始终为空。[Teacher 取证](../runs/K4/training.json) · [逐步冻结模型版本](../runs/K4/tapes/)
