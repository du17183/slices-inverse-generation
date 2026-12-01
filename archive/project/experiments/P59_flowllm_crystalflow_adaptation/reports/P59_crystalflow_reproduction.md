# CrystalFlow 官方最小实例

**PARTIALLY REPRODUCED**。官方 MPTS-52 CSP 权重使用发布配置，在 compute-2 CPU 严格加载 20,943,872 参数。作者 `CSPFlow.sample` 原样运行，每条各 100 次真实 decoder forward，坐标 anti-annealing 斜率 5.0。使用 checkpoint 哈希锁和只作用于该次加载的七个配置类型白名单，仍为 `weights_only=True`。首次加载失败原样保留。

| 输入 | 元素/原子身份 | 周期端点 | Forward | 纯采样 CPU 秒 | 参考匹配 |
|---|---|---|---:|---:|---|
| 玩具 NaCl，N=2 | 保持 | 有限坐标、正体积 50.335 Å³、最短距离 2.822 Å、CIF 回读成功 | 100 | 1.119 | 无参考 |
| 作者 MPTS-52 验证首条 mp-505752，N=15 | CsMnCr(CN)6，保持 | 有限坐标、正体积 332.743 Å³、最短距离 1.052 Å、CIF 回读成功 | 100 | 7.086 | 双向 StructureMatcher 未匹配 |

官方样本只提供组成给模型，未提供参考坐标、晶胞作初始条件；读取参考 CIF 用于提取 Z/N 和结束后匹配。单次端点不构成质量证据。论文 A800 表的用时是其全测试集和候选数口径，本轮两次单例不能用于对比吞吐。两个例子的公式输入、配置、输出 CIF SHA 和失败日志均保存。两次均使用 CPU，无 CUDA 初始化。

[NaCl 数值记录](../data_audit/crystalflow_cpu_allowlist_v2.json) · [NaCl CIF](../geometry_pairs/CrystalFlow_official_CSP_NaCl.cif) · [作者样本数值记录](../data_audit/crystalflow_cpu_author_validation.json) · [作者样本预测 CIF](../geometry_pairs/CrystalFlow_official_CSP_mp-505752.cif) · [作者参考 CIF](../geometry_pairs/CrystalFlow_official_CSP_mp-505752.reference.cif) · [原作者实验](https://pmc.ncbi.nlm.nih.gov/articles/PMC12537960/)
