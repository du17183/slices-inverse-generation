# 相关工作定位

| 方法 | 能力 | 对 P59 的边界 |
|---|---|---|
| SLICES / SLI2Cry | 周期图编码、原生几何构造、MLIP 精修 | 已直接处理周期图条件，是首要同起点系统基线 |
| CDVAE、DiffCSP | 晶体几何生成与 CSP；DiffCSP 支持固定组成 | 固定组成和固定整数周期边需要分别比较 |
| MatterGen | 类型、坐标、晶格联合扩散与属性条件 | 有生成先例，离散与连续机制不同 |
| FlowMM、FlowLLM、CrystalFlow | 晶体流、先验几何到精修、固定化学计量 CSP | 先验到几何流及流形积分均已有 |
| WyckoffDiff、SymmCD、CrysBFN | 对称性或晶体结构表示约束 | 对称性投影给出限制自由度的先例，不等于固定 EconNN 图 |
| PCFM 等约束流工作 | 流采样时的物理约束与可行性校正 | 使“给流加结构约束”不足以作为独立机制；项目身份及适用边界见 P59 新颖性结论 |

【由数据推断】尚未建立新增机制相对已有精修、约束流和图条件生成的可证区别。在已采集样本上也没有学出的速度场与端到端收益。

[SLICES](https://www.nature.com/articles/s41467-023-42842-6) · [CDVAE](https://openreview.net/forum?id=03RLpj-tc_) · [DiffCSP](https://arxiv.org/abs/2309.04475) · [MatterGen](https://www.nature.com/articles/s41586-025-08628-5) · [WyckoffDiff](https://arxiv.org/abs/2502.06485) · [SymmCD](https://arxiv.org/abs/2502.03638) · [CrysBFN](https://arxiv.org/abs/2502.02016)
