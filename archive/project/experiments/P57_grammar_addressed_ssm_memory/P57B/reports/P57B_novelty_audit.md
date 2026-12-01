# 新颖性边界

- 外部可微记忆和内容寻址已有成熟先例。普通内容寻址是 A2 的主要对照，GA-SRM 的可检验差别是将已经消费的合法 U 作为离散槽地址。 [Neural Turing Machines](https://arxiv.org/abs/1410.5401)
- Memory Transformer 和后续 recurrent memory 可用额外记忆 Token、全局信息瓶颈或段间状态。此实现沿原词表 logits，只写已声明节点并在 V 前读一个确定槽。 [Memory Transformer](https://arxiv.org/abs/2006.11527) · [Recurrent Memory Transformer](https://arxiv.org/abs/2207.06881)
- 语法约束生成与持续解析已有 PICARD 等先例。C2 继续负责合法集合。GA-SRM 使用解析事件为残差提供地址。状态空间只是一个公共序列模块，P57-A 依据公开 SSD 数学构造核。 [PICARD](https://aclanthology.org/2021.emnlp-main.779/) · [SSD](https://proceedings.mlr.press/v235/dao24a.html)
- P35 指针决定输出 token 分类，P18 修改 attention 概率。GA-SRM 保留原 LM Head，不使用当前未知目标 V 选择槽。P56 定义机制，P57-A 证实生产正确性，P57-B 通过相同初始节点表和写规则对 A2 比较支持或拒绝收益主张。 [P35 STOP](../../../P35_factorized_structured_head/reports/P35_decision.md) · [P57-A](../../reports/P57A_decision.md)

预注册联合门未通过，关闭 P58。 当前结论按实测单 Seed 评价，公开相关工作的比较不构成广义首创证明。
