# FlowMM 官方接口

【已直接核查】*FlowMM: Generating Materials with Riemannian Flow Matching* 由 Benjamin Kurt Miller、Ricky T. Q. Chen、Anuroop Sriram、Brandon M. Wood 发表于 ICML 2024。FlowMM 是独立 Riemannian Flow Matching 晶体模型，也是 FlowLLM 后段的代码基础。训练用 `src/flowmm/model/model_pl.py` 的速度匹配，随机先验或初始结构通过 manifold getter 转成拼接状态。采样在同文件第 168 行起，投影积分器在固定 `riemannian-fm/manifm/solvers.py`。坐标用平坦环面，晶格通道有长度/角度和 SPD/Gram 型配置，原子通道依配置使用类别表示，CSP 设为固定 `Z` 的空流形。速度场的动态邻居来自 DiffCSP 风格网络。官方 data schema 未包含固定 SLICES 整数电压边或拓扑验收。

【由数据推断】最接近 P59 的复用点是初始几何字段、组成固定和流形积分。增加固定边输入、原子对齐及路径合法性需单独实现验证。MP20、MPTS-52、Perov 的训练入口、配置和划分文件可在源码树追溯。

[ICML 原论文](https://proceedings.mlr.press/v235/miller24a.html) · [固定源码](../official_repositories/flowmm/src/flowmm/model/model_pl.py#L168) · [作者文件树](../literature/flowmm_official_tree.txt)
