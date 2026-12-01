# CFG 数学和真实代码审计

【已直接核查】Ho 与 Salimans 的原始 CFG 在同一个扩散模型内通过丢弃条件联训条件/无条件两分支，并在推理时组合分数估计，论文中的 2021 年早期版本对应 NeurIPS Workshop。P29 的对象是自回归词表。相同前缀、时钟、权重、晶系输入下，先计算 $z_u+\gamma(z_c-z_u)$，再进入原 sampler 的合法性掩码、温度和截断。未截断、温度为 1 时，该公式对应重新归一化的 $p_u^{1-\gamma}p_c^\gamma$，两端点为原 null 分布和原条件分布。[原始 CFG](https://arxiv.org/abs/2207.12598)

【已直接核查】CrystalFormer 固定上游提交 `31bb734a3fd006af49a021921839061e6184cbf1`。`train.py:33–43` 用化学式组成计数并按 Bernoulli 概率置零，`transformer.py:58–63` 再将全零缺失标志路由到专用学习向量。主训练使用同模型联合覆盖两种条件。该固定版本的标准从头采样将给定组成作为单条条件路径；本次从该版本核实的是组成条件丢弃和缺失语义。P29 连续形成能的双 logits 组合在本项目单独实现和检验。[CrystalFormer 官方实现](https://github.com/deepmodeling/CrystalFormer/tree/31bb734a3fd006af49a021921839061e6184cbf1) · [条件丢弃源码](../external/CrystalFormer/crystalformer/src/train.py#L33) · [Null 源码](../external/CrystalFormer/crystalformer/src/transformer.py#L58)

【已直接核查】MatterGPT `model.py:266–315` 将标量经过 `prop_nn` 与属性类型嵌入相加，在属性路径前置；晶系走独立 `sym_nn` 和类型标记，两个栈在后部合并。原 forward 要求属性张量，既有 P14/P17 标量训练中没有形成能缺失状态。P27 无条件预训练有其单独任务与无标签语料，不能直接给同一个已训参数同时提供两种属性条件预测。本轮从共同干净权重训练 G0/G1，G1 的两分支使用同一份参数并保留同一晶系。

【由数据推断】随机化 SLICES 借鉴随机化 SMILES 的训练数据增强思想。分子字符串证据不能替代晶体周期图和重构等价的核查。当前设计的差异在于按晶体分组、周期图见证与几何配对、精确等监督预算的 SLICES 实验。[Randomized SMILES 原文](https://doi.org/10.1186/s13321-019-0393-0)

[MatterGPT 实际条件入口](../../../repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/model.py#L266) · [P27 训练](../../P27_pretrain_transfer/src/model27.py) · [实现](../src/method29.py) · [GPU 调用](../src/run29.py)
