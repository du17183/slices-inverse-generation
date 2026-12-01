# 保留判断及后续验证边界

**STOP。** 当前 CPU 证据不足以启动此 Graph Bias 的 GPU Pilot。

| 项目 | 判定 | 可核查结果 |
| --- | --- | --- |
| 9 对 M0/M1 | True | 同原始 checkpoint、同数据与张量 schema，M1 继续 500 步 |
| 解析与原生一致 | True | 2,141 条 train/val，图与终止差异 0 |
| 严格因果 | True | 160 个共享前缀，图差异 0，非零 Bias 数值差 8.94e-08 |
| 共享 C2 端点门 | False | -0.3344 [-0.3896, -0.2804] nat，Top-1 +2.84 [+2.23, +3.45] pp |
| CPU 构造门 | True | 62.66 μs/token |
| GPU 预算与真实收益 | 未核查 | 零 GPU，此轮只验证 CPU 机制 |

EOS 全集与 C2 可结束前缀均单列。后者的配对 Brier 改善 +0.0708 [+0.0553, +0.0879]。原生可计算的 EOS 分类增益不作为论文的独立模型收益。

P17 Cross-Attention/Gate STOP 原记录沿用，P18 不训练 MatterGPT。基线输入锁确认 M0 来自 P14 原 checkpoint，M1 来自同架构 P17。共同 C0/C2 与固定 24 CPU worker 的结构评价为后续验证的固定参考。本阶段只核查该接口。

[18 个原始文件身份](../data/baseline_identity.json) · [冻结主判据](../configs/preregistered.md) · [详细预测结果](P18_graph_probe_results.md) · [后续路径](P18_architecture_proposal.md)
