# P41 控制组成、晶系与长度后的形成能增量

**独立增量门 FAIL。** NLL 差左减右，负值有利，括号为 10,000 次成对 Crystal Group 95% CI。预设要求两项控制的联合 NLL 改善至少 .02 nat，且区间上界小于零，并同时满足边际护栏。

| 固定 Logistic 对照 | 节点桶 ΔNLL | 密度桶 ΔNLL | 联合 ΔNLL |
|---|---|---|---|
| P8−P3，形成能+晶系 vs 晶系 | -0.1305 [-0.1773, -0.0820] | -0.2198 [-0.2899, -0.1447] | -0.2668 [-0.3354, -0.1950] |
| P5−P4，已控组成+晶系 | -0.0025 [-0.0077, +0.0027] | -0.0067 [-0.0299, +0.0114] | -0.0098 [-0.0344, +0.0100] |
| P7−P6，另控序列长度 | -0.0025 [-0.0093, +0.0043] | -0.0066 [-0.0171, +0.0025] | -0.0075 [-0.0192, +0.0035] |
| P8−P0，相对训练频率 | -0.2849 [-0.3573, -0.2069] | -0.3873 [-0.4742, -0.2930] | -0.5302 [-0.6330, -0.4204] |

形成能对仅晶系或全局基线有清楚增量；加入组成后，联合点估计 −.0098，区间跨零。再加长度后 −.0075，区间下界也未达到预设最小改善 −.02。当前条件编码和验证样本下没有达到组内增量门；不同数据、更有表达力的模型或更严格同配方设计仍可能得到其它结果。组成控制为分数元素向量，仅提供统计调整。长度几乎是规模和边数的确定性组合，预测增量变小有明确的机械解释。Train 与 Validation 合计 N 与 L 的 Spearman 为 0.712。P2/P4–P7 使用部署时未知的真实生成序列或组成，只用作混杂对照。

| 控制 | Train 定义能量四分位 / 晶系 | Validation 组数 | 联合 ΔNLL 与 CI |
|---|---|---:|---|
| increment_comp_sym | energy_Q1 | 66 | -0.0140 [-0.0443, +0.0125] |
| increment_comp_sym | energy_Q2 | 71 | +0.0054 [-0.0134, +0.0258] |
| increment_comp_sym | energy_Q3 | 49 | -0.0360 [-0.1318, +0.0257] |
| increment_comp_sym | energy_Q4 | 52 | -0.0007 [-0.0532, +0.0399] |
| increment_comp_sym | system_triclinic | 7 | +0.0089 [-0.0017, +0.0270] |
| increment_comp_sym | system_monoclinic | 45 | -0.0204 [-0.0799, +0.0273] |
| increment_comp_sym | system_orthorhombic | 45 | +0.0187 [-0.0049, +0.0439] |
| increment_comp_sym | system_tetragonal | 42 | -0.0259 [-0.0656, +0.0051] |
| increment_comp_sym | system_trigonal | 27 | +0.0109 [-0.0163, +0.0408] |
| increment_comp_sym | system_hexagonal | 18 | +0.0309 [-0.0342, +0.1006] |
| increment_comp_sym | system_cubic | 54 | -0.0386 [-0.1249, +0.0147] |
| increment_comp_sym_length | energy_Q1 | 66 | -0.0107 [-0.0299, +0.0053] |
| increment_comp_sym_length | energy_Q2 | 71 | +0.0016 [-0.0137, +0.0159] |
| increment_comp_sym_length | energy_Q3 | 49 | -0.0244 [-0.0592, +0.0025] |
| increment_comp_sym_length | energy_Q4 | 52 | +0.0003 [-0.0273, +0.0290] |
| increment_comp_sym_length | system_triclinic | 7 | +0.0027 [-0.0012, +0.0064] |
| increment_comp_sym_length | system_monoclinic | 45 | -0.0066 [-0.0282, +0.0124] |
| increment_comp_sym_length | system_orthorhombic | 45 | +0.0082 [-0.0106, +0.0268] |
| increment_comp_sym_length | system_tetragonal | 42 | -0.0213 [-0.0509, +0.0053] |
| increment_comp_sym_length | system_trigonal | 27 | -0.0093 [-0.0443, +0.0173] |
| increment_comp_sym_length | system_hexagonal | 18 | +0.0082 [-0.0428, +0.0774] |
| increment_comp_sym_length | system_cubic | 54 | -0.0161 [-0.0470, +0.0063] |

子组未作独立放行；小组区间不稳定、多路径均探索性。 [全部区间](../data/planner_results.json) · [预设门](../config/prereg.md)
