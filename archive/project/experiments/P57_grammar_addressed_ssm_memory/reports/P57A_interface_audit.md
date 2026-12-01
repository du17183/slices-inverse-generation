# 模型与语法接口审计

| 对象 | 冻结路径及行为 |
|---|---|
| MatterGPT | [官方 model.py](../../../repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/model.py#L268) 的第 268–321 行。183 个词，最多 415 输入 Token，512 维，8+8 个 Block。形成能和晶系各自成为对应流的前置 Token。两个流共享 Token 输入，分别做因果 SDPA 后拼接，经 linear、ln_f、原 LM head。 |
| 语法节点 | [官方 strategy 4](../../../repositories/SLICES-v4.0.2/src/slices/core.py#L273) 以元素序列下标 0…n−1 定义节点，随后固定三元组 U、V、周期标签。[增量 State.append](../../../p15_20261122/src/constraints.py#L84) 在读取第一个合法元素时开始节点表，此后每完整读入一个元素词增加一个节点。 |
| C2 | 冻结 [Masks/Prefix](../../P30_constrained_curriculum/src/mask30.py#L63)，结合当前相位、可寻址域、覆盖与剩余 Token。历史 [sample30](../../P30_constrained_curriculum/src/sample30.py#L15) 是逐步采样，无多分支回滚。本轮在同一 C2 合法域下新增缓存事务，用固定 Token 在分支上测试。 |
| P46 KV | 历史 [KVDecoder](../../P17_cross_attention/src/kv.py#L6) 按批写原位预分配 KV。本轮为了完整 prefill、独立快照与同时保留多个分支，使用同层算子、输入投影及位置的函数式 KV，路径按相同语义对比。 |
| P35 | [原实现](../../P35_factorized_structured_head/src/heads35.py#L15) 增加端点指针/空间标签输出。GA-SRM 在原 LM Head 前提供残差，词表概率接口相同。 |
| P18/P49/P53/P54 | P18 改 Attention bias，P49 训练后续 Token，P53/P54 预测图关系。GA-SRM 的在线地址来自已经消耗的 U，不构造额外关系或未来 Token 标签。 |
| P56 | 冻结 [attachment.py](../../P56_innovation_discovery/src/attachment.py#L18) 的实际地址读取只在已消费 U 并切换到 second 状态发生。[确认记录](../manifests/frozen_inputs.json) 绑定具体模型、词表和上游 SHA。 |

环境冻结权重严格加载，模型 eval，未更改已发布 MatterGPT、C0、C2 和训练划分。H20 上只消费固定前缀，不调用采样、重构或训练代码。
