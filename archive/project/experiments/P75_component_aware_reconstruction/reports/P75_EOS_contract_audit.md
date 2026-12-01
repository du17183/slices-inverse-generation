# EOS 与内容预算合同

【已直接核查】BOS 后最多采样 415 个 Token，EOS 消耗一个位置。旧 C2 内容截止规则没有为 EOS 扣位。合法 EOS 仍需完成边事件且覆盖所有声明节点。补丁不能覆盖或替换这两个条件。

P74 保存的 34 个原失败均消耗最后一格。P75 按原 Token 重放，实际 EOS 失败原始记录保留。34 个替代后缀按原保存证书使用，未采样新文本。

[旧 Mask](../../P30_constrained_curriculum/src/mask30.py#L22) · [P74 发现](../../P74_disconnected_graph_reconstruction_audit/reports/P74_EOS_budget_audit.md)
