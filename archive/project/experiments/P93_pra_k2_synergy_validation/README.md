# P93 · PRA × K2 三 Seed 全因子确认

正式的 6,000 条 C2 请求来自 12 个独立训练臂，按 Seed 共享条件和随机请求带。全部正式快照由独立开发集选在 Step 2000。组合相对 K2 的 ALIGNN 联合产出提高 **1.93 pp**，Seed 级 95% CI **[+1.65, +2.22] pp**。这小于冻结的 +3 pp 门槛。共同库外合理唯一率差为 **+3.60 pp**。PRA×K2 差上差为 **+0.13 pp**，Seed 级 95% CI **[−4.89, +5.16] pp**。PRA 的可重构结构收益可报告，当前组合暂不确立为第二创新点。

运行只使用 compute-2 的物理卡 0、6，持卡累计 **1.464980 GPU·h**。每个租约独立计入预算。P93 进程已退出，卡上另有原共享任务。ALIGNN 和 P0 均为形成能代理。等预算辅助面板每格 100 条，与正式面板独立。共享负荷及先行启动 MLE/K2 的顺序会影响完整时间结果。

## 报告与复核

- [冻结合同](reports/P93_protocol.md) · [P92 历史归因](reports/P93_historical_PRA_attribution.md) · [实现和因果性](reports/P93_architecture_and_causality_validation.md)
- [训练和计算账本](reports/P93_training_results.md) · [三 Seed 正式生成](reports/P93_generation_results.md) · [等预算对照](reports/P93_equal_budget_results.md)
- [长距离引用](reports/P93_long_range_reference_analysis.md) · [结构与属性漏斗](reports/P93_structure_property_tradeoff.md) · [因子交互](reports/P93_factorial_interaction_analysis.md)
- [最终裁决](reports/P93_final_decision.md) · [第二创新点及 20 问](reports/P93_second_innovation_recommendation.md) · [逐臂 CSV](reports/P93_experiment_summary.csv)
- [GPU 账本](logs/gpu_budget.json) · [GPU 释放快照](logs/resource_release.log) · [四组结构引用证据](manifests/references/) · [最终核验](manifests/verification.json) · [SHA256](SHA256SUMS)

具体权重、C2 输入与输出、CIF、评分及匹配记录分别位于 `runs/<Seed>/{training,dev,test,budget}`。每个 Seed 的候选快照选择、标签掩码和请求带在该 Seed 的 `manifests/`。原始 PRA、K2 和 C2 代码副本在 `sources/`。新结果的 CPU 汇总入口为 `src/report93.py`。
