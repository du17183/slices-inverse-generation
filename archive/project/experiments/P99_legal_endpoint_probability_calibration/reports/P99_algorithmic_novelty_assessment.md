# P99-I 固定合法质量的创新性

核查日期 2026-11-29。相关工作定位使用原始论文及 P98 的源码核验。

| 工作及方法位置 | 与固定合法质量的关系 |
|---|---|
| Vinyals 等，Pointer Networks，§2.3、式(2) | 历史/输入位置作为类别的先例。该文直接输出输入位置，未定义 SLICES 的词表质量参数 M。|
| See 等，Pointer-Generator，§2.2、式(8–9) | 对全词表分配 p_gen 与源复制质量。PRA 本身沿用这个范式。P99 只在动态 A 内做条件混合，固定 p(A) 且保留 A 外各项。|
| Gu 等，CopyNet，§3.2、式(2–4) | 复制/词表共享归一化项，重复词的候选位置聚合；没有 P99 的 A 内/外切分合同。|
| Merity 等，Pointer Sentinel Mixture Models，§2.1–2.3 | 已有自回归历史位置和词表融合，也已有区分保留的词表质量与历史复制质量的设计，门由 sentinel 决定。|
| Mi、Wang、Ittycheriah，Vocabulary Manipulation for Neural Machine Translation，§3.1 | 随源句改变输出短名单与 softmax；支持集动态化有先例。该文的候选选择与 P99 固定原词表合法质量、端点身份调整的目标不同。|
| Brown 等，Class-Based n-gram Models of Natural Language，§1 | 类/类内分解 (p(w)=p(c(w))p(w\mid c(w))) 已成熟。P99 的 M・q 是动态两块概率空间的同类因子化，质量保持由代数直接得到。|
| Park 等，Grammar-Aligned Decoding，§2–4 | 讨论对语法事件的正确条件化和 future grammaticality。C2 动态候选像逐步合法掩码。P99 调整 A 内条件组成，不等于全序列语法条件分布，也未修改 C2。|
| Guo 等，On Calibration of Modern Neural Networks，§4 | Temperature scaling 用验证集拟合标量置信度，通常不改 argmax。P99 用外部指针分布在 A 内混合，可能改排序。当前只有裸指针历史校准诊断。|

【由资料推断】在已核查的原文中，未定位到“按同一 SLICES 的 C2 原生可见端点恢复原词表质量，并按原 PRA 的节点槽作条件混合”的具体实现。分块概率与凸组合已有先例，SLICES 应用的组合形式不足以单独支持算法原创性。要主张独立创新，需要可识别的归档支持、稳定的条件排序效应和相对原 PRA/C2 的自由生成消融。P99 缺少这套证据，P98 的贡献定位不改。

[Pointer Networks](https://arxiv.org/html/1506.03134) · [Pointer-Generator](https://aclanthology.org/P17-1099.pdf) · [CopyNet](https://aclanthology.org/P16-1154.pdf) · [Pointer Sentinel](https://arxiv.org/html/1609.07843) · [Mi 等](https://aclanthology.org/P16-2021.pdf) · [Brown 等](https://aclanthology.org/J92-4003.pdf) · [Grammar-Aligned Decoding](https://arxiv.org/html/2405.21047) · [Guo 等](https://proceedings.mlr.press/v70/guo17a/guo17a.pdf)
