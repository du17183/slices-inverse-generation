# P28 固定候选池

每解码 64 个原请求，冻结 P14 形成能 seed 42，来源为 P17 M0 已有 C0/C2 推理，按原 ID 0–63 一次锁定，不按性质或有效性抽取，不合并两个解码。目标 −1.0 eV/atom。权重、token、首 EOS、CIF、组归属、P0 数值、P3 诊断均留证。CPU 用同权重 teacher-force 含首 EOS 的输出，记录 raw logP 和每 token logP。无 EOS 的记整个 415 窗的 raw logP，保留原始失败。其值不含 top-p/top-k/C2 mask，因此和生成提议概率有区别。

| 解码 | 原请求 | 原图通过 | 合理 | 结构组 | 历史GPU覆盖请求 | 历史GPU秒 | 历史CPU服务秒 | 概率权重ESS | 阶段 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C0 | 64 | 25 | 25 | 25 | 80 | 7.5311 | 53.0155 | 2.9965 | STRUCTURE_ONLY |
| C2 | 64 | 63 | 52 | 52 | 80 | 8.6415 | 308.9032 | 2.9965 | STRUCTURE_ONLY |

历史时间为全部接触到这 64 个输出的四批合计，每批原为 20，惰性复用没有单独 64 请求的 GPU 实测。当前 MLIP 物性无新独立真实标签。结构参考、几何和验收规则不跨解码合并。P0 校准半宽可得，CHGNet 终点评价门未通过，因此不实例化属性风险对照 M2/M7 的正式选择。输出中 P0 身份只作结构选样后描述。

[冻结候选清单](../data/locked_candidate_pool.json) · [追加组身份](../data/mbr_pool_enriched.json) · [来源和预算](../data/candidate_pool_summary.json) · [选择方法](P28_mbr_selection_results.md)

合理端点保存 P0 分层校准的名义 80% 半宽及上下界。CHGNet 预测单列诊断，所有无端点候选也保留一行。[逐候选概率与区间核查](../data/candidate_proxy_intervals.csv)
