# P98-B Pointer 相关工作

核查日期 2026-11-29。按位置指针、混合语言模型、程序实体检索、图结构动作、晶体表示组织。逐篇完整标题、作者、出版状态与 DOI/arXiv、原始公式或方法位置、实验与消融、作者代码证据以及和 PRA 的差别见 [23 篇对照表](P98_reference_method_comparison.csv)。标有“未核查”的作者代码渠道未用于论证，无代码复现结论。论文数字仅用于定位先例，定义和数据不与 P93/P96 并列作性能对比。

| 机制 | 关键原始证据 | 对 PRA 的含义 |
|---|---|---|
| 输入位置作为类 | Ptr-Net §2.3 式(2) 和表 1 | 地址化与动态类别已存在 |
| 词表＋位置的凸组合 | Pointer-Generator §2 式(8–9)、表1；CopyNet §3.2 相同目标不同归一化 | PRA 复用混合范式，特异性在身份映射 |
| 自回归历史复制 | Pointer Sentinel §2 的历史状态与 sentinel、图4；Pointer Softmax §2.2 | 从因果历史计算 pointer 并进词表有明确先例 |
| 绑定实体、图节点 | Joint variable repair §3 两指针；EntityNLM §2 实体状态；PGN §3 图指针、表3 消融；DGMG §2.3 SELECTNODE | 专门节点或实体身份、动态已存在候选都有先例；PRA 没有显式可更新实体状态 |
| 语法控制与复制 | Yin/Neubig §3 动作分类、TranX §2 语法状态，RAT-SQL §3 表/列身份 | 语法角色驱动指针和约束可分层；PRA 选择的是周期端点声明 |
| 图生成及序列基线 | GraphGen §3.2，GraphRNN §3，GRAN §3，JT-VAE §2，GraphAF §4 | 证明图序列/动作结合结构信息的思路已存在，词表融合空间不同 |
| 晶体 | SLICES, SLICES-PLUS 与 MatterGPT 的方法章节 | 节点编号特征和序列基座已有；域映射本身有可复现的技术价值 |

【由资料推断】当前实现的最高等级 L2。在已读范围中未定位到一模一样的 SLICES U/V 编号融合实现。该观察只用于限定本次对照覆盖范围。

[Ptr-Net](https://arxiv.org/html/1506.03134) · [Pointer-Generator](https://aclanthology.org/P17-1099.pdf) · [CopyNet](https://aclanthology.org/P16-1154.pdf) · [Pointer Sentinel](https://arxiv.org/html/1609.07843) · [PGN](https://arxiv.org/pdf/2006.06380) · [DGMG](https://arxiv.org/pdf/1803.03324) · [TranX](https://aclanthology.org/D18-2002.pdf)
