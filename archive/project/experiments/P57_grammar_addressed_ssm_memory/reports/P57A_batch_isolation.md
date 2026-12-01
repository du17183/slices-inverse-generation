# 批内隔离

两个真实请求在节点数、位置和条件不同的同一 ragged Attention 批内处理，尾部人工 KV padding 被按请求屏蔽。每条流的 SSM 与节点表各自保存。改变批中第二条请求的数值条件与晶系 one-hot 时，第一条请求的 logits、节点、SSM 和 KV 逐位不变。跨请求与重置前代快照拒绝。批和单条的同输入注意力规约差另按冻结容差核验。

CPU 最大 logits 绝对差 **1.43e-06**。H20 该项 **PASS**。 [批实现](../src/model_cache.py) · [回执](../data/cpu_tests.json)
