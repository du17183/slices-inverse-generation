# P50｜历史基线与复用认证



P45 逐格重核 K=2 的 C0/C2 为 153/300、284/300，同曝光 MLE 为 174/300、252/300。P45 的 K=3 与 EA1 均已停止。P46 的三 seed C2 改善与整体 INCONCLUSIVE 并存。P47 CA-MTP 为 STOP。P48 的 GP/S 均未入 Pilot，W3 为按预注册规则选出的开发固定对照。

M1、M2、M5 均通过模型 SHA、同一 P17 初值、P26/P27 数据、P46 seed42 批顺序、相同 AdamW 超参、2,000 更新及逐步原始曝光认证。M5 使用 P48 W3 已有 checkpoint。P50 重新采样所有比较臂。

[P45 原表](../../P45_advanced_sequence_architecture/reports/P45_experiment_summary.csv) · [P46](../../P46_mtp_k2_replication/reports/P46_decision.md) · [P47](../../P47_constraint_aware_mtp/reports/P47_decision.md) · [P48](../../P48_mtp_auxiliary_task_optimization/reports/P48_decision.md) · [模型与数据 SHA](../data/identity_lock.json)

### 各基线名称

M0 为冻住的 P17 Seed 42，M1 为同曝光 MLE，M2 为标准 Parallel K=2，M5 为 P48 的 W3（λ=0.75，在旧开发筛选固定）。TOP 的 T0–T3 和 MuToR 的 R0–R3 分别映射到这四个臂。两个历史训练对照的未来标签各 9,202,069 个。P50 所有正式对照共享新采样，请求的训练 Seed 固定为 42。500 条候选请求取自 50 个与 P45–P49 已用/预留名单无重叠的 A-val 条件 Crystal Group，派生 25 个与这些名单无重叠的批 RNG。每批 20，固定形成能目标 −1.0 eV/atom、匹配晶系条件、T=.9、top-k=50、top-p=.9、序列窗口 415。500 或 300 仅由冒烟计时选择。C0/C2 和重构读数直接复用 P28/P30/冻结 24 核后端。

### 语料包含关系

P26 的 B 表计 24,668 个已审计组件，P27 划分的外部训练 21,680、外部验证 1,141，加上与 A-train 完全重合的 1,847。不能把 A 的 1,847 与 24,668 相加。A-train、A-val、A-test 各 1,847、238、238 个唯一组件，和两个外部 B 分段互斥。P50 只使用已固定 A-train 顺序做同曝光更新，A-val 做主干和结构读出，A-test 留给之后的独立阶段。B 外部无标签与旧 Alex 均不加入。

### 历史判定边界

P46 的三种子试验对 C2 有信号，整体为 INCONCLUSIVE。P47 冻结的 CA-MTP 和 P48 探索的 GP/S 与 P49 Sequential MTP 没有达到放行门。P49 的时钟对照与辅助预测 NLL 的改善已见，但标准 K2 的 C2 合理唯一数为 447/500，Sequential 为 438/500，差 −1.80 pp [−3.34, −0.14]。这些数字只为选择方法提供背景。

[逐文件身份锁](../data/identity_lock.json) · [组计数](../data/data_counts.json) · [成对新请求](../data/requests.json) · [P49 判定](../../P49_sequential_mtp/reports/P49_decision.md)
