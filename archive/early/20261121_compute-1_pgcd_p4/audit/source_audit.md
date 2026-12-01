# 数据和源代码审计

【已直接核查】SLICES v4.0.2 提交 94ef8e079b69c37138159805e3c701b8df87a5d7，工作树干净。原始 CIF 为 cifs_filtered.json 的 2,383 条存储结构。P1.5 冻结组各取同一 CIF 代表，得到 1,903/238/238；按原 CSV 记录逐条验明，使用原始 SLICES 串与两列性质。词表 183、训练窗口 415。P0–P3 各阶段清单、P1.5 冻结划分、P2 输入清单和本轮 SHA 均通过。新产物限于 P4。 [清单验收](hash_verification.json) · [数据源哈希](dataset_manifest.json) · [资源](resource_check.txt)

| 整数图语义 | 官方 v4.0.2 实现与 P4 对齐 |
|---|---|
| 字符与边 | Strategy 4 先识别可选空间群头，其后元素顺序为站点索引。每个边三元组的第三项逐维把 −/o/+ 解成 −1/0/+1。对于 x_v+t 是终点像，反向像移取负。全量 2,379 档案的原子和边列表逐项核对官方 parser。 |
| 反向与去重 | 官方清洗对 u>v 交换端点并翻转符号，去完全相同项。同站点的 t 与 −t 的归一并不由这个交换步骤保证。独立物理重边键取 min((u,v,t),(v,u,−t))，在实际 P4 数据上没有发现需折叠的额外重边。 |
| 规范化 | 官方根据原子序数排序，重映射端点，再重排边和像移列。它是版本化的序列规范化，不能由实现直接保证任意同元素置换、顶点像移选规或任意 GL(3,Z) 下得到同串。秩计算使用整数图而不依赖字符串标准形。 |
| 维数与分量 | 官方 strict 中 b=E−V+K 是无向商图环空间维数，辅以节点、边标签和内部基运算。独立分析按分量计算精确闭环像移秩。官方 check 未要求所有图是单一分量。 |
| 任意整数像移 | Strategy 4 encoder 按符号输出，会把绝对值大于 1 的分量裁为 ±1；P4 图秩先算完整整数权重。用于 48 个盲选 CIF 的序列检查，仅限原样可编码标签，超范围不裁剪。线性基变换的数学性质在整数图层测试。 |
| 邻居 | 使用官方 structure2structure_graph 的 econnn、crystalnn、brunnernn、mininn，分别映射 EconNN、CrystalNN（porous_adjustment=False、weighted_cn=True）、BrunnerNN reciprocal、MinimumDistanceNN。所有方法接同一已存 CIF，不弛豫、不做另行原胞转换。 |

[图接口](../../../slices_baseline_diagnostic_20261120/upstream/src/slices/core.py#L180) · [Strategy 4 解析](../../../slices_baseline_diagnostic_20261120/upstream/src/slices/core.py#L273) · [严格检查](../../../slices_baseline_diagnostic_20261120/upstream/src/slices/core.py#L471) · [规范化](../../../slices_baseline_diagnostic_20261120/upstream/src/slices/core.py#L583) · [全量记录](../periodic_rank/structures.jsonl)
