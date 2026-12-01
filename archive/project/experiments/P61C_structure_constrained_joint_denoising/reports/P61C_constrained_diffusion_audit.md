# Constrained Diffusion，CFG 与多区域补全

【已直接核查】Niels Mündler、Jasper Dekoninck、Martin Vechev，ICLR 2026，MIT，提交 `103c1eb0ec3e26631bc279a4da5e93e248c86bc8`。目标语言 CFG 和包含固定词段与按 MASK 个数标识空洞的正则完成语言做交集，检查是否存在至少一个合法完成。该算法是语法可达性判定，不能等同于精确按整个合法联合后验采样。`constrain_utils.py:755` 将多区域 token 拼成固定片段与 gap，:840 构造完成语言，:345/:709 处理生成候选和可补全。作者提供 SMILES CFG。忽略 gap/终止会扩大支持。

CPU 用官方 gap/EOS 代码 **4 项通过**。完整原生 engine 需要仓库说明的 Python≥3.11 和 Rust bindings；共享实验解释器下尝试导入失败，完整语法引擎未运行。SLICES 静态角色、周期词和有界节点引用可表达；全体节点覆盖、预算及图语义仍需明确状态或额外谓词，不能从 SMILES 语法结果外推。本轮仅借鉴部分状态可补全思想，未启用 A6 全局 CFG 引擎。

[原文](https://arxiv.org/abs/2508.10111) · [作者项目](https://www.sri.inf.ethz.ch/publications/muendler2025constraineddiffusion) · [源码](../official_repositories/constrained-diffusion/constrained_diffusion/constrain_utils.py) · [CPU 证据](../logs/constrained_diffusion_cpu.log)
