# 自适应推理与资源分配的先例

访问 2026-11-25。P56 决策单位为给既有请求的下一段服务额度，不修改 Token 概率，也没有续写分支。

| 文献 | 方法与边界 |
|---|---|
| Successive Halving，AISTATS 2016 | 固定资源下淘汰弱臂的经典多保真控制。按阶段比较预算本身已有先例。[原文](https://proceedings.mlr.press/v51/jamieson16.html) |
| Snell 等，ICLR 2025 | 基于 prompt 难度在 verifier search 和 sequential revision 配置预算，数学推理结果不能外推晶体。[原文](https://openreview.net/pdf/c6b1928c3af73839a4844529a49346b199cffc28.pdf) |
| LLaMPPL，Lew 等 | 用概率程序与 SMC 给粒子加权、重采样，在在线语义约束下引导。作者仓库锁定 Git ref，未执行。[论文](https://arxiv.org/abs/2306.03081) · [代码](https://github.com/probcomp/hfppl) |
| Loula 等，2025 | 语法和语义 SMC，含分子合成。若 P56 开始按权重复制前缀将与该类机制重叠。[论文](https://arxiv.org/abs/2504.13139) |
| Twisted SMC，ICML 2024 | 用 twist 近似全序列目标，含粒子与归一化常量。固定池无未走分叉，不能估计其偏差。[原文](https://proceedings.mlr.press/v235/zhao24c.html) |
| SOL，ICML 2026 | 冻结 LLM 隐藏态按步选稀疏/剪枝和量化。P56 决策分配请求后缀或 CPU 重构服务，不改变算子。[原文](https://proceedings.mlr.press/v306/akhauri26a.html) |

同项目外部 P10 已检验原串缓存后的周期等价去重，额外可免任务时间只有 0.107% 上界。无证据将 E2 同构作为跳过 E3 物理重构的通用许可证。 [P10](../../../../experiments/20261121_compute-1_mattergpt_p10/README.md)
