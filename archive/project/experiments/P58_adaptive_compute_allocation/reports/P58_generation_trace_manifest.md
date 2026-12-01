# 可追溯的历史轨迹清单

[规范化 JSONL.gz](../data/observed_trace_manifest.jsonl.gz) 共 **4,024** 条，P46/P55 3,000，P39 四臂 1,024。原始 token 与候选唯一 ID、参考组/父组、训练 seed、权重、模式、前缀 SHA、已知 parser、成本粒度、失败和结构关联分开列。末端结果与决策输入放在同一物证文件以便复核，回放 `Candidate` 与 `Outcome` 的接口将二者拆开，策略只读取前者和完成后的反馈。

P46 结构存在于每 seed/M3/模式的 `reconstruction/endpoint`，可从原 outcomes 文件的 `evidence_dir` 复核。原 `matching.json` 为成对结构图与训练外资格。几何距离只覆盖历史代表，截断重算后新增代表如不在矩阵中明确缺失并报告 `geometry_n`。P39 从 per-endpoint CSV 读取同一冻结 StructureMatcher 类，独立配对复核了合理 B1 候选中 **127** 个同组成配对、**46** 对直接互配，历史类相等关系 **0** 处差异。重放使用已完成结构的类反馈，在 B1 观察域里等价于只匹配已经可见的候选。未读取新结构或生成任何新后缀。

[全部输入和直接匹配的 SHA256](../manifests/inputs_and_feedback_sha256.csv) · [匹配复核](../data/matcher_feedback_audit.json) · [冻结划分](../data/splits.json) · [预测器系数](../data/predictors.json)
