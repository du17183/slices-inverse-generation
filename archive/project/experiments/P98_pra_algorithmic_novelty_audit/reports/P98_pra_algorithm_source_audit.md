# P98-A PRA 源码审计

【已直接核查】L1–L6 使用下方索引。模型是两个 MatterGPT 因果流（目标性质、晶系），拼合、线性投影、最终 LayerNorm 得到 `h`。普通预测头产生 183 维 logits，PRA 在该头之后工作。

| 机制 | 实际实现 | 公式 | 相较前作 | 证据 |
|---|---|---|---|---|
| 节点身份 | 元素 token 在声明块中出现一次便增加一个编号，0 起按声明顺序，最多 20。等元素不同节点占两个槽；同节点的所有边引用映射回同槽 | j = 声明序号，输出 ID = STOI[str(j)] | 语法定义的引用身份；没有独立 ID embedding 或可训练身份表 | L1、L2 |
| 历史记忆 | 批训练从第一个元素位置起 gather 连续声明状态；占位键可来自后位，但候选掩蔽。推理声明时写投影键，普通引用不更新键 | K_j = W_k h_decl(j) | 类似前缀指针缓存，且以声明位置定址 | L1、L2、L4 |
| 动态候选 | 前缀合法、至少一个已声明节点，边阶段允许下一步 U 或 V；偏移 2 表示下一步周期标签，走原头。EOS 输入后关闭 | r = good ∧ n>0 ∧ phase≠2，S = {0,…,n−1}∩{0,…,19} | 生长的节点槽；不检查是否可闭合 | L1、L2 |
| 指针分布 | 单头，两个独立无 bias 512→96 投影。无 Value、键归一化、多头、额外温度或 Query 门 | S_j = qᵀk_j/√96，mask 后 log-softmax | 使用缩放点积而非经典 Ptr-Net 的加性匹配 | L2 |
| 词表融合 | 门由当前 h 产生，标量按位置，sigmoid；属性和晶系间接经 h 进入。logaddexp 在数字 token 槽融合 | (1−α)P_vocab + α∑_jP_ptr(j)1[token=STOI(j)] | 与 Pointer-Generator 同类概率混合，使用声明身份到编号而非复制元素/OOV | L2、L3 |
| 因果可见性 | 给定已消费 x_t 可见宣告到 t；预测 x_(t+1)。首个元素前无候选；下个 U 可以与另一个元素声明或 EOS 竞争。V 的 C2 合法集另外计算 | d(j) ≤ t；r=0 时原 logits | 与解码器标准因果 mask 叠加；与闭合判据分层 | L1、L2、L6 |

解析状态的 `n` 名义上会对所有元素角色计数，但第一个边 token 后再遇元素即令 `good=false`，路由关闭，故开路时计数等同有效声明数。编号槽和词表 ID 是一对一的，不能把同元素多个声明做概率相加。无候选时只给 slot 0 一个内部安全位置（其余情况按 support），`where` 丢弃完整伪分支；其概率从不对模型输出生效。

训练调用 `Structured.forward` 对整个教师前缀并行，`full_state` 由前缀累积构造。历史工程测试还包含强激活门因果检查与 full/masked/cached 比较。本次按档案读证及纯数学复核。K2 的附加块由 combined hook 捕获对齐的 `ln_f` 输出，沿用原词表头，不读指针的键或概率；K2 推理两种臂都只用主头。模型对指针的监督来自最终融合 CE，源码无显式节点检索辅助损失。P93 以同一初始化、D20000 数据、相同 Seed 批带、2000 更新训练，另有封存的不同训练预算面板。

- L1 [角色表、前缀解析及增量状态](../../P92_structured_transformer_architecture/src/models92.py:15)
- L2 [Pointer 初始化、融合、前缀与增量缓存](../../P92_structured_transformer_architecture/src/models92.py:159)
- L3 [MatterGPT 双流、logits 与 CE](../../P92_structured_transformer_architecture/src/models92.py:240)
- L4 [StructuredCache 与原 checkpoint strict 初始化链](../../P92_structured_transformer_architecture/src/models92.py:288)
- L5 [PRA-K2 接线](../../P93_pra_k2_synergy_validation/src/combination.py:11) · [历史激活因果测试](../../P93_pra_k2_synergy_validation/manifests/active_pointer_causality_cpu.json)
- L6 [历史生成入口，固定 C2](../../P86_large_scale_transformer_innovation_search/src/generate86.py:29) · [P93 固定协议](../../P93_pra_k2_synergy_validation/reports/P93_protocol.md)
