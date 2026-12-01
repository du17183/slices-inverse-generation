# 四个官方仓库与 CPU 机制级复现

| 仓库 | 固定提交 | 许可 | 机制测试 |
| --- | --- | --- | --- |
| AutoGraph | 3dd81701f533781e390919f0858a57dd5e4089ab | BSD 3-Clause License | PASS original Cython SENT roundtrip |
| G2PT | e8957613d82ca5fdb916f6d63f76110d9431f5e9 | MIT License | PASS |
| Graph-Generation-MLE | 7d8452648e1834827527ab08688447148f11f42a | 同级许可文件未核查到 | PASS imported isolated official importance statistic |
| graph-generation-vi | be94db88ae1b8cba6fbefc18482c65164fc82c06 | MIT License | PASS official ELBO fragment |

- **AutoGraph** 的 Cython sample_sent 与 reconstruct_graph_from_sent 在原始 ndarray 及 nx 同构夹具实际回环通过。作者使用带邻域的随机轨迹（SENT），论文 Section 4.4 比较 SET/SENT 在 Planar 的验证 loss 和 VUN，另做采样 top-k 消融。它的公用去自环、去孤立点及 coalesce 不能直接用来重写带平移多重边的 SLICES。P62 复用完整边及局部邻域遍历的原则。[论文与消融](https://arxiv.org/html/2502.02216v3#S4.SS4) · [官方 wrapper](../official_repositories/AutoGraph/autograph/datamodules/data/sent_utils_wrapper.py)
- **G2PT** 的原始 bfs_with_all_edges 在含环及弦的夹具保留所有普通图边一次。源码同文件 randperm_node、to_seq_by_bfs、to_seq_by_degree 管理节点重编号和边次序。该过程将普通分子节点/边记录变成 next-token 目标，在分子生成上使用训练后自回归模型。P62 把 BFS 的搜索单位变为 SLICES 边事件并固定原有声明。[论文](https://arxiv.org/abs/2501.01073) · [官方 BFS 源码](../official_repositories/G2PT/datasets_utils.py:265)
- **Order Matters** 的原公式片段在双结构两顺序夹具准确返回 ELBO。官方 train.py 第 135 行扣除重复排列的 log multiplicity，第 145 行计算 log joint 对 log proposal 的差的期望。helper.py 的 sample_legal_perm 与 compute_repetition 分别体现可行排列提议及重复数估计。P62 使用去重后的显式有限字符串列表。[ICML 原文](https://proceedings.mlr.press/v139/chen21j.html) · [官方训练](../official_repositories/graph-generation-vi/train.py:135)
- **Graph Generation MLE** 公开的 _statistic 在可枚举分布精确返回 log mean exp(log joint−log proposal)，训练通过可学习排序提议和变分目标。发布仓库根目录未发现许可文件，P62 的训练代码独立实现数学目标。[JMLR 原文](https://jmlr.org/papers/v24/22-0337.html) · [官方估计器](../official_repositories/Graph-Generation-MLE/metrics/likelihood.py:45)

【已直接核查】测试覆盖抽象图和合成概率夹具。AutoGraph 首次缺 Cython，独立目录补充固定 wheel。第二次测试包装器误把返回的序列和映射当一个数组，按公开函数签名拆开后通过。完整官方训练或论文性能复现超出本阶段执行范围。[机制测试](../logs/upstream_cpu_final.log) · [原仓库身份账](../literature/upstream_identities.json)
