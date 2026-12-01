# 三种约束介入

1. 规则指标为合法集合是否小于 183 词表。第 t 步只喂 BOS 后已提交 t 个 Token 给 P30 Prefix，预算 B=415−t。覆盖只在像标记提交一整条边时更新。遮盖类型和实际移除质量分别存档。
2. 压力 r=Σ_{v∉A} softmax(z)_v，用未代入温度、未套 top-k/p 的真实 H1 logits，MLE 与 MTP 各算。同一历史前缀的合法 mask 两模型共享。用训练 MLE 的三个定量区间定义低、中、高，主比较高与其余两组合并。M0 共享起点和 K2 自身阈值作为敏感性。
3. 真实候选介入按冻结原始流程。先除以 T=.9，分别用于 C0 和 C2 两分支，后者屏蔽非法 token，再调用原生 top-k=50、top-p=.9，然后 softmax。Top-1 来自原 logits，k 的 tie 按源代码保留。top-p 是实际经过 top-k 的核支持。保存 k、p 支持中被屏蔽个数、前后集合对称差/Jaccard、完整归一化分布 TV 和历史所选词的两种概率。TV 无过滤时数学等于 r。空合法集合的概率归一化未定义，保留原因，生产 C2 EOS fallback 明确另列。C0/2 的随机采样没有重做。

[原生 C2 解码](../../P30_constrained_curriculum/src/sample30.py#L16) · [原生 top-k/p](../../../p15_20261122/src/infer.py#L28) · [P55 Mask](../src/masks55.py) · [概率重放](../src/metrics55.py)
