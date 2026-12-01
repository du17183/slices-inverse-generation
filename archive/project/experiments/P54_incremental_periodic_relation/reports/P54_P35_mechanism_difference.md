# 与 P35 Pointer、P18/P19/P20 的区别

| 方案 | 原实现真正作用的对象 | P54 对照 |
|---|---|---|
| P35 H2/H3 | 单个当前输出位置以动态节点查询替代/分解端点 logits。H3 当前边三个位置为 U、V、周期标签。 | 枚举已声明节点对，监督未来多条余边，不替代原 LM Head。P54 已计算固定键的二值预测和组合事件，完整集合头和联合训练待证。 |
| P18 | 增量图特征进入注意力及 logits 的概率试验。 | P54 复用其 parser，不注入 Transformer attention bias。 |
| P19 | 对当前语法合法端点集合条件归一化，修改当前目标的概率读出。 | P54 保留 C2 掩码合同，不改 H1 合法化分母。 |
| P20 | 经认证的同晶体视图，对结构整体表示做对比和检索。 | P54 对齐部分图与余边标签，诊断等信息视图覆盖；未与 P20 比较同一任务的性能。 |

P35 固定主干性能已有记录，完整边 Top-1 H3−H0 为 −13.22 pp，95% CI [−15.23, −11.38]。这说明已测指针头失败，不能推出所有结构辅助监督均失败。P54 在训练位置上有可检验区别。若最终实现只有独立候选 BCE，它主要是已有链路预测迁移。把若干 P35 的单边预测叠放不会生成共同视图标签，也无法自动求出多重边的联合分布。

[P35 Head](../../P35_factorized_structured_head/src/heads35.py#L15) · [P35 判定](../../P35_factorized_structured_head/reports/P35_decision.md) · [P18 Parser](../../P18_graph_attention_cpu/src/prefix_graph.py#L30) · [P19 判定](../../P19_legal_endpoint_loss/reports/P19_decision.md) · [P20 判定](../../P20_multiview_contrastive_cpu/reports/P20_decision.md)
