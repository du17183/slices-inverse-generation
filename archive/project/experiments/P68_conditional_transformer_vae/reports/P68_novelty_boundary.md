# 创新性边界

1. 在本轮检索覆盖内未找到可确认采用相同 SLICES 规范的普通条件 VAE，也未找到与上述 MatterGPT+C2 精确一致的公开实现。该结果不能证明文献上的首创。[MatterGPT](https://arxiv.org/abs/2408.07608) · [SLICES-PLUS](https://www.sciencedirect.com/science/article/pii/S026412752500276X)
2. 晶体周期结构的全局潜表示与性质条件先验都有先例。CDVAE/Con-CDVAE 的空间生成和本试验的因果 Token 解码不同。[CDVAE](https://arxiv.org/abs/2110.06197) · [Con-CDVAE](https://arxiv.org/abs/2403.12478)
3. 分层潜变量、按结构成分拆分潜信息、图结构约束解码均有先例。可验证的候选增量是对 SLICES 电压图的边三元组、端点影响和 C2 闭合事件建立可干预的条件潜表示，随后与同预算的全局 CVAE 和确定性控制对照。[Ladder VAE](https://arxiv.org/abs/1602.02282) · [JT-VAE](https://proceedings.mlr.press/v80/jin18a.html) · [图句法 Transformer VAE](https://arxiv.org/abs/2311.08579)
4. P68 只测标准全局 CVAE。KL 热身、条件先验、插值、已有通路加性投影均为已知办法或适配。层次、事件可解释性和周期拓扑潜变量联合机制均未验证。
