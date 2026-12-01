# C2 复制及回滚

对已存真实 C2 前缀做两个指定合法节点声明，分别验证 NodeMemory、SSM、KV 物理分离。两层快照、两次连续回滚、重放同一后续 Token，核对相同状态逐位一致。非法 EOS 和 BOS 被原掩码拒绝，分支解析器和节点版本同步。事务包含请求身份、generation、条件、Token 位置、EOS、所有 KV、NodeMemory 和 SSM。没有从当前 logits 抽取 Token。C2 源文件和采样规则维持冻结。

CPU **PASS**，H20 **PASS**。 [快照](../data/cpu_branch_snapshots.pt) · [GPU 快照](../benchmarks/cuda_branch_snapshots.pt)
