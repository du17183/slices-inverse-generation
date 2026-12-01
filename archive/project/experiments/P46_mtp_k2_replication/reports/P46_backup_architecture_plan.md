# P46 备选架构

## K=2 过门

保留 K=2 作为有效的 SLICES 适配，优先诊断 H1 在节点、端点与周期边上的贡献。任何 P45 EA1 之外的新机制均需独立提出和预注册，与 K=2 与冻结 MLE 做同曝光、等参数、等推理对照，严格保护 C0、训练集外计数和几何。不能从本轮 K=2 的普通预测跨度推导新方法成立。

## K=2 未过门

关闭当前固定跨度 MTP 配置。下一个架构优先 Attention–Mamba-2 混合。真实训练池长度分布与 P45 的 128 中位数决定先做 kernel 和因果缓存门。训练长度 68/128/253/415 以及实际 batch 1/20/32 时分别测 forward/backward、单 Token decode 和 cache 显存。从仓库原始层替换最小模块并保留至少一层 Attention，另设等参数纯 Attention 及同初始化对照。核对 causal 替换未来后缀、跨长距离节点引用、短序列与 415 的端到端合理唯一结构/分。若 H20 没有合适 fused kernel 或实际短序列吞吐无明显改善、端点引用大幅退化，停止该方案。当前未安装或运行 Mamba。初始工程控制严格同设备和 dtype，估算 0.2–0.5 GPU·h，须另立方案才执行。 [Mamba-2 论文](https://arxiv.org/abs/2405.21060) · [原始实现](https://github.com/state-spaces/mamba) · [既有实长审计](../../P45_advanced_sequence_architecture/reports/P45_mamba_hybrid_feasibility.md)。

潜变量 VAE 是第二备选。只有前两线无可接受收益时才开展低维 encoder + 原自回归 decoder 的 oracle／prior 差异检验。固定预算比较输入 z 是否真被使用、先验样本是否保持合法性、新颖性和几何分布。现有 1,847 条条件拟合数据支持工程原型，能否覆盖多模式仍未验证。本轮不训练潜模型。 [P45 潜变量可行性](../../P45_advanced_sequence_architecture/reports/P45_latent_generation_feasibility.md)。
