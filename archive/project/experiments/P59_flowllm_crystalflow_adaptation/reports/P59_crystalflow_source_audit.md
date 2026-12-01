# CrystalFlow 官方接口

【已直接核查】*CrystalFlow: a flow-based generative model for crystalline materials* 由 Xiaoshan Luo 等发表于 Nature Communications 16, 9267 (2025)。CrystalFlow 用 `CSPFlow` 与 `CSPNet` 进行流匹配。晶格用 polar 分解、对称矩阵 log/exp 六维表示；坐标采用周期规则；原子种类可生成或由 CSP 配置固定。 `flow.py:190` 是训练 forward，`:419` 进入 sample，`cspnet.py:400` 与 `:475` 从当前几何构边并消费条件嵌入。作者 MPTS-52 CSP 发布配置 `pred_type=false`，无需预测原子类型。固定组成、冻结某字段或生成空间群条件结构都没有声明固定任意整数电压图。官方 sample 初始化来自训练定义的先验，没有预训练权重支持的 SLICES Stage 2 后验残差接口。

作者论文主 CSP 指标在 MP-20、MPTS-52 测试集报告。常用 100 次积分，坐标 anti-anneal 斜率 5；MP-CALYPSO-60 压力样例也用 1000/5000 步。100 步不是普适要求。图神经网络逐步在周期空间计算消息，组成固定时原子通道不演化。作者比较以 A800 记录耗时。

【由数据推断】其可用作者权重使几何引擎更容易执行验证，但使用同一初始几何时需要新增模型入口并校验先验分布影响。单结构 CSP 最小复现与固定拓扑适配分开判定。

[CrystalFlow 原论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC12537960/) · [采样函数](../official_repositories/CrystalFlow/diffcsp/pl_modules/flow.py#L419) · [周期网络](../official_repositories/CrystalFlow/diffcsp/pl_modules/cspnet.py#L400)
