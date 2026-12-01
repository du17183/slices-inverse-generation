# 原 C2 状态机与源码

【已直接核查】原自然采样经 P71 调用 P30 的 `decode`，用 `Masks.allowed_ids(Prefix, 415−t)` 限制 logits，再做 top-k/top-p 和 multinomial。位置从 BOS 后计 0。自然请求统一 415 步，首 EOS 后 C2 只接受填充 EOS。空集合才注入强制 EOS，P71 自然 C2 无此事件。 [P71入口](../../P71_composition_topology_geometry_diagnosis/src/generate71.py#L139) · [P30采样器](../../P30_constrained_curriculum/src/sample30.py#L16)

| 阶段 | 可消费动作 | 提交语义 |
| --- | --- | --- |
| header | 头部 trie 子词元或首元素 | 终态头部允许进入 atoms，头部距离来自原词表 |
| atoms | 元素声明或 U | 连续端点索引和节点上限 20 |
| edge | U 或全覆盖 EOS | EOS 不检查图周期秩、连通分量或重构器能力 |
| second | 已声明节点 V | 暂存 U、V；尚未提交 |
| image | 周期标签 | 提交有向三元组；更新端点计数、覆盖与重复键 |
| ended | EOS 填充 | 不可延长原首 EOS 之前的晶体 |

按阶段用 P15 慢版 `State.allowed` 与 P30 优化 `Masks` 作逐位置集合等价核查。保存原有有向边和标签，重复键用于统计，C2 本身不禁止重复。 [状态更新](../../../p15_20261122/src/constraints.py#L72) · [预算掩码](../../P30_constrained_curriculum/src/mask30.py#L6) · [P43事件分割](../../P43_structured_sequence_research/reports/P43_event_representation_audit.md) · [逐位置状态](../prefix_replay/C2_states.jsonl.gz)
