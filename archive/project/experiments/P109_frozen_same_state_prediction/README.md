# P109 · Frozen Same-State Paired Prediction Audit

**科学裁决 CONDITIONAL GO，B2 独立 GPU 验收 PASS。**

256 个 Pilot 晶体的超额合法分布 JS 为 **0.1562 nat**，95% CI **[0.1365, 0.1766]**。另 237 个 held-out 晶体为 **0.1653 nat**，95% CI **[0.1424, 0.1888]**。A–A 两批 logits 逐位一致，负对照通过，独立结果超过冻结阈值 0.010 nat。样本集中于 EOS 边界，现无严格配对的自由生成结构和属性终点。保留三 Seed 训练禁入和全量扩展门。

独立 B2 验收在 compute-2 H20 GPU6 完成，包含一次非计时原始 logits 取证。正式 1,440/1,440 条读出等价，P96 实测两臂同为 200/240 合理 CIF。两个 GPU 租用均已释放。科学预测的 GPU 用量为 0。

- [历史数据复用审计](reports/P109_Historical_Data_Audit.md)
- [封存配对协议](reports/P109_Paired_Prediction_Protocol.md)
- [256 组 Pilot](reports/P109_Pilot_Results.md)
- [独立测试与漂移分析](reports/P109_Drift_Analysis.md)
- [独立 B2 GPU 验收](reports/P109_B2_GPU_Acceptance.md)
- [裁决和边界](reports/P109_GO_STOP_Decision.md)
- [漂移曲线](figures/p109_position_drift.pdf)
- [冻结身份与配对索引](manifests/pair_lock.json)
- [交付核验](manifests/delivery_verification.json) · [SHA256SUMS](SHA256SUMS)

原始预测位于 `data/pilot_logits.npz`、`data/test_logits.npz` 与 `b2/raw_trace/`。正式计时与原始张量记录分列。断点、异常、重复和 P96 初次未进入计算的路径均保留。哈希覆盖报告、代码、原始结果和日志。暂存缓存及 `.pyc` 不纳入交付清单。
