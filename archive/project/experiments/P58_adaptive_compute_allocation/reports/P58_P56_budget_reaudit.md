# P56 双预算真实源码与结果复核

【已直接核查】原代码在 `contexts` 从 P55 取前 64 位置的状态与压力（26–54 行），`cohort` 连接 P46 M3 的 500×3×2 个已有终点、worker service、端点合理性、冻结重复图与几何（56–77 行）。`out_of_fold` 按训练/验证 Crystal Group 四折拟合，简单分数为合理概率/预计 CPU 成本，复杂分数加熵、压力及其他状态特征，另试固定可见前缀密度序（89–110、145–176 行）。政策对同一已经生成的候选池作排序，在 CPU worker 服务预算截断。真实服务成本在结果评估才扣费，全部端点及失败均保留。

【已直接核查】第二条预算曲线单独执行 `500×64` 的固定前缀槽开销，按 `415−64` 给一次已记录后缀的继续额度。每条请求至多保留一个原有后缀。源码没有 CUDA 计时分解、实际暂停复活、重复抽样、在线重构回传，也没有针对 StructureMatcher 单独分配预算。P56 的 C3 继续价值在设计文件里明确 BLOCKED。标为“双预算”指两项独立离线诊断，无法从归档证明真正 GPU/CPU 联合调度。

【已直接核查】重新按原匹配图和归档策略选择集合复算 144 个策略×模式×训练种子×预算格子的合理数、合理唯一数和训练外合理唯一数，全部对齐。半数 C2 CPU 服务预算，FIFO **695**，Simple **982**，RiskPerCost **983**，Density **982**。复杂相对 FIFO **+288**，相对 Simple **+1**（旧 50 组区间 **[−14,+18]**）。C0 同阈值 FIFO **399**，Simple **289**，RiskPerCost **345**，Density **355**。旧 CI 的方法为对冻结已选代表的组贡献重抽，并非重做每次匹配或调度。C0 的增量只能相对弱的 Simple 报告，FIFO 在该预算更强。

[原始代码副本](../src/P56_adaptive_frozen.py) · [历史选择和数值](../../P56_innovation_discovery/adaptive_inference/selected_requests.json) · [预算台账](../../P56_innovation_discovery/adaptive_inference/budget_curves.csv) · [原结论](../../P56_innovation_discovery/reports/P56_adaptive_search_novelty_audit.md)
