# P79 低资源 LoRA 条件生成

**CONDITIONAL GO。** 25% 数据 LoRA-K2 在 500 条独立配对请求上的 ALIGNN 联合产出为 46.6%，全量 Full-K2 为 48.0%。差值 −1.40 pp，中心化 95% CI [−4.31, +1.50]，未达 −2 pp 非劣效门。相对同数据 Full-K2，严格库外合理唯一率增加 7.4 pp，主联合产出增加 1.6 pp，后者区间跨零。在共同训练时钟上，A4−B2 的主终点为 −17 pp，辅助面板每臂 100 条请求。

LoRA-MLE 训练 118 万参数，LoRA-K2 含独立辅助块训练 433 万参数。同卡同批测速未显示普遍显存或速度节省。下一方向仅建议独立低资源子集的固定秩复核。结论覆盖一个训练种子、一个 D25 子集、一个条件窗口和两套代理评价。

六个新训练臂各完成 2,000 步，两条历史 Full-D100 轨迹通过身份核验后复用。新评估 9,700 条物理请求。持卡 1.075493 GPU·h，授权上限 4 GPU·h。GPU5、6 上的 P79 进程均已退出。

- [最终裁决与 18 个问题](reports/P79_final_decision.md)
- [锁定协议](reports/P79_protocol.md) · [数据与 LoRA 工程合同](reports/P79_data_budget_and_implementation.md)
- [训练与资源](reports/P79_training_results.md) · [正式生成与配对区间](reports/P79_generation_results.md) · [核心数据 CSV](reports/P79_experiment_summary.csv)
- [数据、参数与计算效率](reports/P79_data_parameter_compute_efficiency.md) · [低秩容量](reports/P79_lora_capacity_analysis.md) · [后续建议](reports/P79_next_algorithm_recommendation.md)
- [Pareto PDF](figures/P79_pareto.pdf) · [封存选步与权重 SHA](manifests/selected_steps.json) · [GPU 账本](logs/gpu_budget.json)

CPU 夹具首次过滤为空，经保留日志后改用同一 D25 内最短的两条。训练快照 CPU 装载与落盘权重逐张量一致，优化器与 RNG payload 均核验，实机训练过程无中断。报告首次容量分析误选原生线性层，改用适配器注册表后重新执行 CPU 分析。短测速冒烟的权重字段指向父权重，仅用作工程测试。开发、测试和等资源面板逐块记录实际快照 SHA。

[文件完整性](manifests/integrity_receipt.json) · [复现负载回执](manifests/resume_payload_verification.json) · [文件校验清单](SHA256SUMS)
