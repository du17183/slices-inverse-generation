# P108 · B2 工程固化与结构前缀漂移

**B2 工程 CPU PASS。P109 训练准入 BLOCKED。** 本轮使用 compute-2 CPU，实际 **0 GPU·h**，冻结 checkpoint 新模型前向 **0**。

- **部署。** [独立 B2/B0 入口](inference/scheduler_interface.py) 与 [默认配置](inference/scheduler_config.json)，22 项旧回归与 7 项接入复现通过。覆盖动态补入、请求身份、状态隔离、缓存槽、取消、异常和原子快照恢复。真实模型只 strict load。生产 GPU parity 待单独验收。
- **历史性能。** P107 的 B2 生成段 25.705→20.739 秒（−19.3%），合理唯一 CIF/min 89.846→93.316（+3.86%），两路保持 200/240 合理唯一和 190/240 共同库外。历史时钟和新 CPU 验收分账。
- **机制。** P104 给出 5,201 个严格同结构组、2,320 个结构，缺匹配 logits。P38 给出 62,529 个完整旧向量，但严格跨前缀配对为 0。已有时间漂移、属性响应、全序列边序敏感证据。未测得同状态序列化漂移的大小或终点关联。6 项数学 CPU 检验、32 篇先例去重完成。
- **裁决。** SSDC 属于标准对齐一致性形式。CGDR 的真实后继标签和 PDTR 的增量证据缺失。冻结 P109 设计备查，未开训练。若重新审议，先限于独立的前缀预测取证。

[20 问与五张结果表](reports/P108_final_decision.md) · [前缀数据](reports/P108_prefix_group_data_audit.md) · [诊断](reports/P108_prefix_drift_diagnosis.md) · [候选](reports/P108_algorithm_candidates.md) · [论文去重](reports/P108_novelty_audit.md) · [CPU 资源](manifests/P108_CPU_resource_ledger.json) · [历史身份](manifests/P108_historical_manifest.csv) · [文件校验](SHA256SUMS)。

CPU 记录的两轮分组与其余测试合计 189.52 秒墙钟，含一次目录缩写 P30 歧义的失败核查。随后改用锁定全路径，复核通过。缓存目录属于临时运行副产物，交付校验只纳入证据和源码。

## 核验命令

从本目录启用 [CPU 环境](src/runtime.sh) 后，使用同一冻结解释器依次运行 `src/scheduler_tests.py`、`src/diagnostic_tests.py`、`src/prefix_group_builder.py`。分组和数据脚本会写同目录结果，复现报告需要独立副本。已封存目录的只读验证命令为 `sha256sum -c SHA256SUMS`。历史配置和执行合同在 [预登记锁](manifests/prereg.sha256)。

