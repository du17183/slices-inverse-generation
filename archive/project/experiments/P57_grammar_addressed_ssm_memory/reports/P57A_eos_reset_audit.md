# EOS 与请求重置

仅原 C2 允许的合法闭合前缀消费 EOS；键值缓存不接收终止后的填充。旧 P30 采样包装器的 EOS padding 保持原定义，比较模型到第一个 EOS 为止。提前 EOS、合法 EOS 后再传 Token、非法 BOS、越窗与跨请求 restore 明确拒绝，原分支保留。重置需新 generation，初始 SSM 和 NodeMemory 全零，有效已声明节点数 0。特定的 C0 冻结旁路直接运行旧模型完整 forward。

[事务测试](../tests/contracts.py) · [CPU 原始事务](../data/cpu_branch_snapshots.pt)
