# CPU 合同单测

总状态 **PASS**。各测试组和机器回执如下。

| 组 | CPU | GPU 回执 |
| --- | --- | --- |
| historical_coverage | PASS | — |
| baseline_identity | PASS | PASS |
| recurrence | PASS | PASS |
| full_vs_incremental | PASS | PASS |
| branch_rollback_batch_eos | PASS | PASS |
| causal_prefix | PASS | PASS |

第一轮输入审计发现 P46 的 token_ids 不含 BOS。按冻结 decoder 的输出合同重建 BOS 后回放。首次 ragged batch 实现发现位置索引把批维广播到时间维，修复了位置张量形状，保留失败日志。CPU 前向时 CUDA 屏蔽，最终测试记录 CUDA 尚未初始化。

[第一次日志](../logs/cpu_attempt_001.log) · [批量失败](../logs/cpu_attempt_003.log) · [最终 CPU 回执](../data/cpu_tests.json) · [测试代码](../tests/contracts.py)
