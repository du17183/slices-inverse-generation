# M1-Reserve Source Audit

**M1-Reserve 是在历史 M1-Base 上做解码期预算预留。** 每次请求只采一条序列。历史 M0 指原生 MatterGPT，Base 指 M1-Base，EOS 经回归与 Base 等价。

| 核查项 | 实际定义 |
| --- | --- |
| 历史模型 | P1.6 B 使用 P1.5 本地训练种子 42 的 clean.pt，183 词、415 窗口、8 层参数、8 头、512 维、双路径。P1.7 用本地训练种子 43、44、45 的同构权重。 |
| M1-Base | 语法掩码、节点覆盖、去同边和反向重复边、禁止零像移自环。合法 EOS 还要求单一商图连通分量且整数周期格指数为 1。 |
| Reserve 增量 | 元素、首端点、第二端点与平移阶段检查余量。若本边之后余下 U 个未覆盖节点、c 个组件，预留至少 max(⌈U/2⌉, c−1) 条完整边。 |
| 请求数 | P1.6 B 为 1,000/臂，10 批×100，EOS 行复用 Base。P1.7 为 500/臂/权重，10 批×50，三权重共 1,500 对。 |
| 计算预算 | 415 最大步数，分组全部结束或 dead 后整批早停并补 PAD。前向逐批记录。历史 Extended 才用 463。温度 0.9、top-k 50、top-p 0.9，配对内共用通过抽查的 KV 缓存模式。 |
| 性质模型 | 只输入 MatterGPT 性质条件。采样时无额外性质打分、择优、重抽或回填。 |
| 结构重建 | 生成后统一 CPU SLI2Cry。历史使用经审的晶格基检查覆盖层及固定 NequIP。历史完整结构返回与本轮要求的真实优化器收敛分开。 |

[ReserveState](../../../slices_baseline_diagnostic_20261120/p16_20261120/src/reserve_prefix.py:7) · [M1-Base 终止与自环](../../../slices_baseline_diagnostic_20261120/p15_20261120/src/experimental/prefix_state_machine.py:45) · [实际采样与计时](../../../slices_baseline_diagnostic_20261120/p16_20261120/src/sample_p16_B_executed.py:40) · [种子 42 权重路径](../../../slices_baseline_diagnostic_20261120/p16_20261120/configs/gpu_run.sh:27) · [三个独立权重](../../../slices_baseline_diagnostic_20261120/p17_20261120/src/sample_reserve.py:15) · [重建接线](../../../slices_baseline_diagnostic_20261120/p16_20261120/src/evaluate_phase.py:37)

PGCD 增量更新并查集、周期像移与有理秩，B5 的后续预算含秩亏。M1 已有覆盖与连通预算，终止条件另含周期格指数 1。真实训练 CSV 第 280 行为秩 3、双分量，原生严格通过。两者都接受它的内容词元，PGCD 放行 EOS，M1 拒绝。人工单分量、满秩、指数 2 的例子同样区分它们，且该人工例未过原生严格门。预测试据此区分“秩 3”与“整数平移生成全格”。 [CPU 对照](../pgcd/results/m1_scope_controls.json)

若三臂看到产出差，还需用同终止约束的消融确认来源。放宽连通、平移格指数或零像移自环，均可能改变接受集合。单靠三臂终点无法把差异归到 PGCD 的秩预算。 [配对预算设计](../configs/paired_comparison_design.md)

P1.6 B 的 959→989/1,000 是 Reserve 对 M1-Base 的完整结构返回，差 +3.00 个百分点，95% CI [2.10, 3.90]。平均生成时间由 0.0748 到 0.0779 秒/请求。P1.7 三个本地训练权重的完整结构返回平均差 +11.20 个百分点，层级 95% CI [6.53, 16.73]。这两份结果没有 PGCD，也没有相同 GPU 时间或相同端到端预算的配对。 [P1.6](../../../slices_baseline_diagnostic_20261120/p16_20261120/reports/P16B_budget_reservation.md) · [P1.7](../../../slices_baseline_diagnostic_20261120/p17_20261120/reports/P17A_reserve_multiseed.md)
