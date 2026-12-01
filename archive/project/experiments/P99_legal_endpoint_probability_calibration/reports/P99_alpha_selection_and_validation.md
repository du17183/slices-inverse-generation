# P99-F α 选择与留出检验

**BLOCKED_INSUFFICIENT_HISTORICAL_LOGITS。** α=0.25、0.50、0.75 都没有运行。未依据结果选择 α，未报告 Dev 或 Held-out 收益或任何固定质量检验，P92 未参与确认。`alpha_sensitivity.csv` 保留每个预指定位置的状态。原词表和原裸指针的描述性结果来自冻结原始概率，不是固定质量生成结果。

封存配置保留两阶段规则：优先用可配对的结构 group ID；同一 ID 在每个 Seed 和各臂落入同一 SHA256 取模分区。所有同一结构的 Token 同进同出。以开发 Conditional NLL 选 0.25/0.50/0.75，差≤10⁻⁸ 选较小者，冻结后只在评价集检验一次。三训练 Seed 分列，结构或请求内部重抽仅辅助。因为准入不通过，本轮没有把该规则落实为结果分割或调参，不把现有统计称作 α 的独立验证。

[封存统计配置](../manifests/analysis_config.json) · [准入裁决](../manifests/admission.json)
