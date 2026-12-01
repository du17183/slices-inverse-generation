# PGCD P1 Experiment Report

**前缀安全 PASS，正式实验因资产门 BLOCKED。** 本轮恢复 P0 已封存的 4 个 PGCD CPU 模块，先用 SHA 检查 P0 交付。compute-1 只做 CPU 验证和权重元数据审计，用于正式比较的 GPU3 未启动，GPU4 没有接入。本轮 MatterGPT 模型前向、生成请求、SLI2Cry 重建和新性质评价均为 0。没有扩展 AMFR。

## 恢复与终止实证

| 确认项 | 实测 |
| --- | --- |
| 训练/验证支持 | 1,906 / 477 条，全部原生严格有效且在 183 词表与 415 上限内。 |
| B1–B5 回放 | 每臂训练 272,317 词元、验证 69,783 词元，每臂误拒 0 条。所有逐序列输出与 P0 逐字节一致。 |
| 周期秩与连通 | 训练与验证均观测到最小秩 3。训练第 280 行有两个连通分量，PGCD 合法 EOS，M1-Reserve 拒 EOS。PGCD 的连接剪枝关闭。 |
| 剪枝数学 | BFS/重排方向与增量状态核对 12,636 个真实边前缀，剩余预算下界对随机可补全图核对 34,534 次。 |
| 终止/采样接口 | 5 项 CPU 单测通过，含关掩码对原生采样函数和 CPU RNG 等价、空集失败、有向周期边、低维可选及多镜像。B5 状态机在预定终止语义下恢复。模型权重级 GPU 等价性仍待冒烟。 |

[逐条 CPU 复核](../pgcd/results/prefix_rows.jsonl) · [各臂完整计数](../pgcd/results/prefix_gate.json) · [双分量与子格对照](../pgcd/results/m1_scope_controls.json) · [CPU 单测](../pgcd/logs/cpu_sampling_tests.log)

## 正式三臂

原生 B0、M1-Reserve、PGCD B5 的固定量、等 GPU 时间与等端到端资源均未运行。五个种子和 45 个待比较单元已登记，实测指标为空。旧 P1.6 的 M1-Base vs Reserve、P1.7 的三份本地权重结果只支持其历史规则收益。 [前瞻设计](../configs/paired_comparison_design.md) · [五种子台账](../pgcd/results/per_seed_results.csv) · [机器判定](../pgcd/results/decision.json)
