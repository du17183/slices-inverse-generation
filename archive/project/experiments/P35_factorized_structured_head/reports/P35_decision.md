# P35 最终判定

**STOP。** 语法、序列化、概率路由和因果合同通过。真实冻结主干上，U/V 指针在三个种子均明显弱于普通端点分类，完整结构头也弱于原始头和近等参数平坦头。

| 核心差值 | 点估计及 95% CI |
| --- | --- |
| H2−H1 U Top‑1 | -28.38 [-30.76, -25.97] pp |
| H2−H1 V Top‑1 | -15.66 [-17.70, -13.82] pp |
| H3−H0 完整边 Top‑1 | -13.22 [-15.23, -11.38] pp |
| H3−H4 完整边 Top‑1 | -12.99 [-15.03, -11.15] pp |
| H3−H0 完整边 NLL | +1.1250 [+1.0403, +1.2082] nat |
| H3−H0 周期标签准确率 | -0.18 [-0.43, +0.07] pp |

| 预写项 | 判定 |
| --- | --- |
| H2−H1 U | FAIL |
| H2−H1 U support | FAIL |
| H2−H1 V | FAIL |
| H2−H1 V support | FAIL |
| H3−H0 U:all:top1 | FAIL |
| H3−H0 V:all:top1 | FAIL |
| H3−H0 edge_exact | FAIL |
| H3−H0 edge_nll | FAIL |
| H3−H4 U:all:top1 | FAIL |
| H3−H4 V:all:top1 | FAIL |
| H3−H4 edge_exact | FAIL |
| H3−H4 edge_nll | FAIL |
| tau harm | PASS |

边是固定真实前缀下的三词联合命中。未进行 GPU Pilot、C0/C2 自由生成或重构，耗用 0 GPU·h；几何质量、唯一率、约束介入和生成速度未测。证据约束于三个形成能 M1、32 维指针、固定主干和 200 次更新。包括已预训练头与新指针初始化差异，因此不能断定任何 Pointer 参数化或端到端训练都会失败。

P35 可作为论文中可复用的输出层对照与阴性消融，当前不能当作第二个独立创新点。[机器决策](../data/decision.json) · [设计与门禁](../config/design.json) · [逐种子结果](P35_frozen_head_probe.md) · [相关工作](P35_novelty_audit.md)
