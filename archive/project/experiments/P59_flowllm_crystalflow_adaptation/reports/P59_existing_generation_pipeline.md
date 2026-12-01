# MatterGPT 到三维 CIF 的接口

【已直接核查】MatterGPT 产生 SLICES → C0 或 C2 处理生成策略 → v4.0.2 解析原子与整数周期边 → SLI2Cry Stage 1 构造目标 → Stage 2 非重心嵌入与几何优化 → Stage 3 MLIP 弛豫 → 结构验证和性质评价。P59 的输入图来自已冻结 P26 样本，X0 是截取在 Stage 3 入口处的 Stage 2 真几何，正式 B0 为完整 Stage 3。P59 边标签由整数胞偏移定义。传给模型的固定整数边和从新几何提取的邻居关系必须分别记录。

【由数据推断】若以后精修，只能在 Stage 2 与统一的最终评价之间插入同起点对照。组件收益由合理唯一结构、周期图复提取、配对几何质量及端到端开销裁决。解码失败或没有 Stage 2 的请求不得从产出率分母删除。

[Stage 2/3 包装器](../cpu_tests/pair_audit.py) · [冻结输入清单](../data_audit/historical_inputs.csv)
