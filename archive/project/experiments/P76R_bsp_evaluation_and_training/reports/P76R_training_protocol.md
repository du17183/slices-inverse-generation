# BSP 正式 Pilot 合同

P76-R 复用 P76 的 16 项测试通过版 `bsp.py` 与冻结 v4.0.2 结构生成入口。正向为原条件 MLE，反向只输入完整 SLICES 与首个 EOS，预测 train-only 归一化属性。使用 masked Huber，缺失标签不参与，真实零带隙保留。维持原 C2、原合理性/匹配后端和原初始化。

| 组 | 定义 |
|---|---|
| A0 | 同初始化冻结 MatterGPT + C2 |
| A0-T | 同 A0，T=1.08 |
| A1 | 共享初始化的 Conditional MLE |
| A2 | 共享初始化的 K2 Parallel MTP，复用 P46 |
| A3 | 共享初始化的 BSP |
| A4 | A3 的无结构属性配对对照，仅乱序反向属性，保留正向属性和全部标签边际 |

训练预算上限 4 GPU·h，compute-1 物理 0–3 共享。正式训练首先验证前向、反向、存档、原输入与 RNG，锁定 1 个训练 Seed。沿 P46 固定 optimizer 与 batch，100–300 开发步，从 .1/.3/1 锁定一个辅助损失权重。最多每臂 2,000 步，初始及 250/500/1000/1500/2000 存档。先由开发性能冻结统一训练步数和等计时存档方式，按验证规则定主要 checkpoint。分别统计等曝光与等 GPU 时间，后者优先。生成 500 配对请求/臂，阈值沿 P76-R，联合产出相对 MLE 至少 +3 pp，95% CI 下界 >0，合理唯一率最多降 2 pp，并通过 K2、强冻结、Shuffled 及多评价器对照。

正式锁状态为 **NOT RUN**。冻结数据、评价阈值、词表、历史权重和 C2 均保留。未到启动阶段的训练权重选项和请求未作为已运行资产记账。

[P76 模型实现](../../P76_bidirectional_structure_property_mattergpt/src/bsp.py) · [P76 16 项日志](../../P76_bidirectional_structure_property_mattergpt/logs/CPU_contract_tests.log) · [P46 配置](../../P46_mtp_k2_replication/config/plan.json)
