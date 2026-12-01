# MatterGPT 原始模型和评估接口

- 本轮严格加载本地同一个 MatterGPT v4.0.2 权重。采用 183-token 字典和 415 输入位置的已认证 checkpoint，固定 D20000 划分。能量与晶系各前置一枚条件表示，两个独立 8 层因果流、8 头、512 通道。两个流串联后做 1024→512 映射与 LayerNorm。共享输出为无 Bias 的 512→183，词嵌入与输出不绑权。原权重总计 51,370,496 参数。
- 官方入口的 Pre-LN block 使用显式 Q/K/V 投影、因果 SDPA、4× GELU FFN 和残差。标准 KV 每层按位置写入，以原模型的条件 Token 为位置零。P92 保留其 learned absolute embedding、位置、权重和输出顺序。真实权重和全长测试在 [架构清单](../manifests/architecture_audit.json) 和 [415 回执](../manifests/actual_415_contract.json)。
- C2 在输出上应用原始动态节点引用与闭合预算，阈值和 tokenizer 未改。C0 共享模型输出但不调用 C2 mask。结构超时和失败均保留在分母。原重构、参考匹配、ALIGNN/P0 保持旧合同，目标 −1.00 ±0.35 eV/atom。
- P88 的实际角色和事件表使用官方策略 4，边由 U/V/周期标签组成。两个索引词元可在头部多义。HET、PRA、FEPT 共享可见解析。对于无效 C0 后缀，指针和新状态读出按实现回退或保留已提交状态。完整训练事件不能进入模型输入。
- 官方代码路径 [model.py](../../../repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/model.py)。冻结 C2 [constraints.py](../../../p15_20261122/src/constraints.py)。部署版 [KV](../../P17_cross_attention/src/kv.py)。布局和 checkpoint 均以本地版本为准。

[全量角色交叉核对](../manifests/P92_event_corpus_check.json)覆盖 D20000 的 2,876,001 个预测锚点与 1,024,249 次已见事件提交。按官方事件审计表移位后，错误提交和未知状态均为 0。对生成时未识别的历史串，状态只承担模型读出，最终合法性由未改的 C0/C2 和冻结结构评价判定。
