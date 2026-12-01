# 已计量的生成与验证成本

【已直接核查】历史 P46 标准 K=2 使用 next-token head，所有 batch 为 20×415 槽。生成秒数是历史批次窗口墙钟，包含 Python parser、mask 与状态更新，非纯 GPU active time。CPU 分项墙钟是各 worker 内计时的和，有重叠，不能和 24-worker 管线墙钟或 worker CPU 秒相加。Matcher 墙钟是归档完整工作流，包含参考和指纹等联合环节。

| Seed | 解码 | 生成批次秒 | 物理前向 | padding 槽位 | worker CPU 秒 | 24 worker 墙秒 | Matcher 墙秒 | 重构分项墙秒 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | C0 | 44.67 | 10375 | 207500 | 746.84 | 38.57 | 2.51 | 735.75 |
| 42 | C2 | 49.49 | 10375 | 207500 | 1378.72 | 63.44 | 3.75 | 1359.62 |
| 43 | C0 | 44.16 | 10375 | 207500 | 618.09 | 31.16 | 2.51 | 607.83 |
| 43 | C2 | 49.55 | 10375 | 207500 | 1454.03 | 68.47 | 4.54 | 1433.75 |
| 44 | C0 | 50.45 | 10375 | 207500 | 690.25 | 34.18 | 2.52 | 679.08 |
| 44 | C2 | 51.04 | 10375 | 207500 | 1556.94 | 72.53 | 4.17 | 1535.62 |

【已直接核查】P39 一组实际共用一次 prefill。B1/B2 的历史臂表均记进同一 prefill 归因，横向比较时不得再叠加两臂。日志的 batch 前向与 token 受缓存、提前停止与行 padding 影响。

| P39臂 | 批次秒之和 | 共用 prefill 秒 | parser 秒 | 前向计数 | row-token | 新增位置 |
| --- | --- | --- | --- | --- | --- | --- |
| B0 | 28.909 | 0.000 | 1.308 | 4991 | 106472 | 56416 |
| B1 | 3.942 | 0.489 | 0.079 | 663 | 51863 | 2212 |
| B2 | 3.342 | 0.489 | 0.060 | 549 | 49649 | 1627 |
| B3 | 28.618 | 0.000 | 1.275 | 4948 | 105870 | 53343 |

| 分项 | 历史覆盖 | 可用于 P58 的计量 |
| --- | --- | --- |
| Prefix Prefill | P39 每块，P57-B 固定 128 块微基准 | 逐候选 GPU active NA |
| Token Decode | P46/P39 批次墙钟、forward、row-token，P33 microbenchmark | 不可给新批次按 token 换算秒 |
| Parser / C2 Mask / Prefix State Update | P39 block parser、P30 mask 缓存基准与 P55 逐位置状态 | 无三项逐候选计时，P46 不从整批均摊 |
| CIF 重构 / 合法性 | P46/P39 逐候选 worker CPU 和 worker 的 parse、graph、reconstruct 等服务阶段 | 可回放已有候选的 CPU 服务成本，不含独立 Matcher |
| Matcher / 指纹 / 属性代理 | 冻结距离、结构去重和 proxy 可重算，历史 CPU 评估汇总 | Matcher 的逐候选实测 NA，指纹与代理也无独立逐迹成本 |
| Cache Snapshot / Restore | P33、P57-A/B 汇总独立基准 | 不可归因到 P46/P39 的历史某条后缀 |
| 真实端到端流水线 | 标准策略 P30/P46 有原始阶段时钟，P57-B 为服务段吞吐 | P58 新调度的并发、积压和缓存成本 NA |

[逐批 P39 归档](../data/p39_cost_attribution.json) · [P46 分项](../data/p46_cost_attribution.json) · [P57-B 微基准](../../P57_grammar_addressed_ssm_memory/P57B/reports/P57B_inference_efficiency.md)
