# P100-C NIAM 局部节点记忆

每个样本用语法声明顺序定义局部槽 j。节点 ID 仅在该样本内有效。词表数字映射为 STOI[str(j)]，同元素不同节点始终保留独立槽和声明位置；同节点被多次引用时读同一个槽。一旦读入，声明隐藏态在单个前缀内部固定。未声明位置在取键前屏蔽，分数 softmax 前再次屏蔽。

本轮采用零初始化残差形式以保持与原 PRA 的起点一致：

```text
k0_j = W_k h_decl(j)
r_j  = E_elem(e_j) + E_position(d_j)
k_j  = k0_j + 0.25 [LN(k0_j + r_j) − LN(k0_j)]
```

E_position 数据是声明 token 的绝对位置，不将 Node ID 输入全局 embedding。Element、Declaration 两个单项消融均从原 Q/K 起点训练，NIAM_Control 与 NIAM 参数张量数和维度完全一致，让额外表权重作用于声明隐藏态的归一化通道，控制只增加容量。B0 只重新优化 Q/K。参数、同元素误选、重复出现、合法节点 Top‑k、MRR 和 NLL 分别报告。合法数字映射单射时，裸头的节点和数字 Token 指标数值相等。最终融合是另一读出。

## 同节点前两次引用

以 (结构组、节点 ID) 聚合后取最早两次端点，每 Seed 1,987 个重复节点。两次同预测可能两次都错，故单列双正确率。

| 变体 | 节点 / Seed | 两次均正确 | 两次预测同一节点 |
| --- | --- | --- | --- |
| Original | 1987 | 19.28% | 75.12% |
| B0 | 1987 | 32.02% | 50.71% |
| NIAM | 1987 | 32.46% | 50.91% |
| NIAM_Control | 1987 | 32.29% | 50.80% |

[逐 Seed 复核](../manifests/first_second_reference_consistency.csv)

[模型与对照源码](../src/reference100.py) · [节点结果](P100_node_identity_results.csv)
