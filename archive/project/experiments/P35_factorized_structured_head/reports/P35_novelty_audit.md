# P35 相关工作和技术边界

核查时间 2026-11-23。协议中的 arXiv:1412.6312 是旋转带电黑弦的引力电磁扰动论文。结构化输出参照 Tsochantaridis 等对相互依赖标签的研究，自回归分解按链式法则实现。P35 使用词交叉熵。[原编号](https://arxiv.org/abs/1412.6312) · [结构化预测原文](https://jmlr.org/papers/v6/tsochantaridis05a.html) · [Sequence to Sequence Learning](https://arxiv.org/abs/1409.3215)

| 方向 | 直接核查与对 P35 的约束 |
| --- | --- |
| Pointer Networks | §2.3 用 \(v^\top\tanh(W_1e_j+W_2d_i)\) 对输入位置打分。输入元素数决定输出支持集，后续选择可以依赖上一选择。P35 用缩放点积，选择已声明节点。[Vinyals 等，原公式](https://arxiv.org/html/1506.03134) |
| 神经组合优化 | 注意力路径模型按输入节点打分并屏蔽不可行动作。源码的 _get_log_p 和 _one_to_many_logits 给出掩码及注意力打分实现。[Kool 等](https://arxiv.org/abs/1803.08475) · [作者代码](https://github.com/wouterkool/attention-learn-to-route/blob/master/nets/attention_model.py) |
| 自回归图与分子生成 | DGMG 把加点、加边与选择目的节点分开。DGL 的 ChooseDestAndUpdate 拼接源和候选节点向量并打分。MoLeR 根据已有分子图选择附着或边候选，并预测键型。GraphRNN 和 GraphAF 也建模结构化建图步骤。[DGMG](https://arxiv.org/abs/1803.03324) · [DGL 代码](https://github.com/dmlc/dgl/blob/master/examples/pytorch/dgmg/model.py) · [MoLeR](https://arxiv.org/abs/2103.03864) · [MoLeR 源码](https://raw.githubusercontent.com/microsoft/molecule-generation/main/molecule_generation/layers/moler_decoder.py) · [GraphRNN](https://proceedings.mlr.press/v80/you18a.html) · [GraphAF](https://arxiv.org/abs/2001.09382) |
| Graph-to-Sequence 与 SMILES | Graph2SMILES 用图作输入进行反应与逆合成预测，输出是 SMILES。分子图中已有基于候选节点表示的输出先例，是否存在与本版完全相同的 SMILES 指针串行化未核实。[Graph2SMILES](https://arxiv.org/abs/2110.09681) · [作者代码](https://github.com/coleygroup/Graph2SMILES) |
| 晶体自回归 | CrystalFormer 按空间群和 Wyckoff 位置生成晶体，Wyckoff Transformer 建模对称位置的分布。SLICES 给出带周期平移标记的商图，MatterGPT 逐词解码。所核查来源未见同一冻结词表下的 U/V/周期三分支替换，结论限于这些来源。[CrystalFormer](https://arxiv.org/abs/2403.15734) · [Wyckoff Transformer](https://proceedings.mlr.press/v267/kazeev25a.html) · [SLICES](https://pmc.ncbi.nlm.nih.gov/articles/PMC10622439/) · [MatterGPT](https://arxiv.org/abs/2408.07608) |
| 语法约束解码 | PICARD 以增量解析拒绝不合法 Token，XGrammar 构建词掩码。P35 在继承的冻结 C2 候选集内学习分数。[PICARD](https://aclanthology.org/2021.emnlp-main.779/) · [XGrammar](https://arxiv.org/abs/2411.15100) · [XGrammar 代码](https://github.com/mlc-ai/xgrammar/blob/main/docs/start/constrained_decoding.md) |

本轮技术增量是适配 SLICES 周期边的节点键与端点条件化、混合前缀上的原生概率质量守恒和无损串行化。分解和指针已有直接先例。冻结主干探针没有收益，当前定位是 **面向 SLICES 边事件的输出参数化迁移与消融**，不足以支撑独立论文创新。[实验判定](P35_decision.md)

