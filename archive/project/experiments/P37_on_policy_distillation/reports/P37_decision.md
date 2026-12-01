# P37 最终判断

**STOP_AFTER_PILOT。** 这是 Seed 42 单次 Pilot，在每臂、每种解码 128 请求上作出的放行判断。CPU、同前缀监督和冻结教师合同通过。以等监督 Token、等更新的 K4 对比 K1–K3，并计在线前向和抽样成本。正式三 Seed 资格为 FAIL。三 Seed 正式实验、K5 及 Prefix-only 均未启动。

| C0 关键比较 | 绝对差 [95% 配对 CI] |
| --- | --- |
| K4−K0 自身非法质量 pp | -0.3179 [-0.4517, -0.2028] |
| K4−K3 自身非法质量 pp | -0.1534 [-0.2295, -0.0818] |
| K4−K0 违例率 pp | +8.59 [-1.56, +19.53] |
| K4−K3 违例率 pp | -1.56 [-10.94, +8.59] |
| K4−K0 合理唯一率 pp | -7.03 [-16.41, +2.34] |
| K4−K3 合理唯一率 pp | +2.34 [-7.03, +11.72] |
| K4−K2 合理唯一率 pp | +0.00 [-11.72, +10.94] |
| K4−K1 合理唯一率 pp | -1.56 [-10.16, +7.03] |

| 类别 | 比较 | 预写门 | 判定 |
| --- | --- | --- | --- |
| 机制 | K4−K0 | own_mass_ci | PASS |
| 机制 | K4−K0 | violation_gain | FAIL |
| 机制 | K4−K3 | own_mass_ci | PASS |
| 机制 | K4−K3 | violation_gain | FAIL |
| 结构 | K4−K1 | min_gain_CI | FAIL |
| 结构 | K4−K1 | reasonable_gain | FAIL |
| 结构 | K4−K1 | diversity | PASS |
| 结构 | K4−K1 | mae | PASS |
| 结构 | K4−K2 | min_gain_CI | FAIL |
| 结构 | K4−K2 | reasonable_gain | FAIL |
| 结构 | K4−K2 | diversity | FAIL |
| 结构 | K4−K2 | mae | FAIL |
| 结构 | K4−K3 | min_gain_CI | FAIL |
| 结构 | K4−K3 | reasonable_gain | PASS |
| 结构 | K4−K3 | diversity | PASS |
| 结构 | K4−K3 | mae | PASS |

1. P36 的固定前缀与自由生成结果不同，提示存在轨迹偏移。P37 主比较同时改变了 Prefix 来源和散度，不能确定该偏移为主要根因。
2. 真实 C0 在线 rollout 共 1,600 条，提供 239,697 个有效监督位置，通过预写长度门。
3. 冻结 Teacher 在学生实际合法前缀上得到 C2 目标，首犯处仍评分且随后截断。掩码与逐词概率复算通过。
4. 自身前缀非法概率下降。首犯为 K4 67/128、K0 56/128、K3 69/128，两个违例率对照均未达到放行门。访问分布、实际采样截断和生成长度可能影响这两种读数的关系，本轮无法分解各自原因。
5. K4 C0 合理唯一 60/128，K0 为 69/128，K3 为 57/128。
6. 训练预算匹配的 Offline Soft KD 和 RFT 的结构对照与区间见上表。
7. K4 C0 几何距离 0.4720，K3 为 0.4632，RFT 为 0.5293。相对 RFT，几何护栏和形成能代理 MAE 护栏均失败。K4 代理 MAE 0.6179 eV/atom，RFT 为 0.4240，配对组差 +0.1939 [+0.0436, +0.3434]；全请求代理命中数分别为 26 与 44。MAE 各臂仅在可评价的合理结构上计算，命中率同时保留全部请求分母。
8. 严格等 GPU 时间对照未完成，总持卡 0.15982 GPU·h。
9. 当前有 SLICES 动态 C2 及首犯截断的工程机制。独立增量需相对同任务、同预算的 Offline KD、RFT 和普通 GKD 反事实成立。当前只有一个训练 Seed，证据不足以把本版写为独立算法创新。

[机器判定](../data/decision.json) · [输出对照](P37_C0_C2_generation_results.md) · [等算力](P37_equal_compute_analysis.md) · [文献新颖性](P37_novelty_audit.md)
