# 相关工作与独立增量

| 方向 | 已核查机制 | 本轮边界 |
|---|---|---|
| D3PM（Austin 等，NeurIPS 2021） | 离散转移与吸收噪声通用框架 | 算法族基础，非 P60 贡献 |
| MDLM（Sahoo 等，NeurIPS 2024） | 连续吸收扩散、SUBS、简单 NELBO | 训练内核直接来自此机制 |
| GenMol（Lee 等，ICML 2025） | SAFE 片段条件编辑与重新遮蔽，置信度调度 | 完整边事件类比有明确先例 |
| Block Diffusion（Schiff 等，ICLR 2025） | 自回归按 block，块内扩散和历史 KV cache，可处理动态 EOS/句长 | 官方训练/采样、文本权重，commit `1c3e8f43d88dfbcee5ff2aa6932a9e74b31ae1d7`，Apache-2.0。本轮未训练。可比方案要求完整事件块不是硬裁文本等长块 |
| DiGress（Vignac 等，ICLR 2023） | 图离散去噪，节点/边类别及图条件，附录含固定子图再扩散 | 保持部分结构的图修复早有先例 |
| 已查子图修复工作 | Editing Partially Observable Networks via Graph Diffusion Models 探讨缺损子图恢复 | 不能将图依赖 inpainting 宽泛表述为首次；本轮检验具体的 SLICES 带周期标签边事件与匹配消融 |

查阅日期 2026-11-25。只登记已打开作者原文和仓库。已核验官方仓库的来源和许可见输入清单；对未克隆的相关方法不推断本地权重可用性。检索词覆盖 masked diffusion inpainting、fragment remasking、subgraph diffusion、periodic graph SLICES、event-level structured sequence，无法支撑全领域排他性创新声明。

[离散扩散 D3PM](https://arxiv.org/abs/2107.03006) · [MDLM](https://arxiv.org/abs/2406.07524) · [GenMol](https://proceedings.mlr.press/v267/lee25o.html) · [Block Diffusion](https://openreview.net/pdf?id=tyEyYT267x) · [其官方代码](https://github.com/kuleshov-group/bd3lms) · [DiGress](https://openreview.net/pdf?id=UaAD-Nu86WX) · [子图修复论文](https://openreview.net/pdf/317b567309735a8a9ed080a20680821c68b6bd15.pdf)
