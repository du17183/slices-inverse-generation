# 论文新颖性边界

已有 FlowLLM 说明可将一个模型供应的晶体初值交给流模型精修。SLI2Cry 自身已经先用整数周期图重建再几何优化。CrystalFlow、FlowMM 支持流形参数化及固定组成条件。WyckoffDiff、SymmCD、CrystalFlow 有对称性相关晶体生成。PCFM 及晶体扩展已把可行域修正加进流采样。P59 实际建立的是 SLICES 整数边身份、原子规约和几何复提取验收合同，并发现原生邻居变化的反例。没有证据证明这套组件已经构成一条有收益的独立精修算法。

未来独立主张至少依赖能够处理整数电压规范的可检验拓扑保持条件、能处置映射多解和断裂可行域、有对症消融，以及同时间/同 X0 的优化对照。调用新势、加入空间群标签、减少 ODE 步数或条件边张量均不足以支撑论点。当前最扎实的论文措辞是“固定周期图作为输入时，晶体几何路径仍可能使原生邻居拓扑变化”。

[FlowLLM](https://arxiv.org/abs/2410.23405) · [PCFM](https://proceedings.neurips.cc/paper_files/paper/2025/hash/eacce1f7d11e2c3a7568468e0eff5d33-Abstract-Conference.html) · [约束流的分子与晶体扩展，ICLR AI4Mat 2026 workshop](https://openreview.net/pdf?id=QVQjDmIFg0) · [SLICES](https://www.nature.com/articles/s41467-023-42842-6)
