# P41 几何多样性与去重

**P41 的生成多样性未核查。** 本阶段的 921 个历史重构 JSON 仅用于定义历史训练／验证分离时的生成结构组。StructureMatcher 按约简式建桶，ltol=.2、stol=.3、angle_tol=5°，双向同意才合并；同字面 Token 序列辅助识别失败请求，不能认证没有三维端点者的几何等价。用于训练外新颖性的参考数据和几何距离方法仍取历史 P30 冻结定义。

P30-A 的 C2 已知几何均距是 C0 的 77.7%，几何门未通过。此处作为历史护栏证据，未将其转写成 P41 计划引导的效果。任何放行的后续比较应在相同候选数和固定墙钟下记录合理唯一、训练外合理唯一、组成分布、原始及等量几何距离，再对唯一结构类做 Bootstrap。无结构的请求保留在全请求分母。阈值为几何至少保留原 C2 的 90%，合理率下降的容忍为 5 pp，训练集外合理唯一数需要排除实质下降。 [P30 冻结几何代价](../../P30_constrained_curriculum/reports/P30_decision.md#L3-L13) · [冻结几何定义](../../P30_constrained_curriculum/reports/P30_diversity_analysis.md) · [历史结构组](../data/closure_historical_endpoints.csv)
