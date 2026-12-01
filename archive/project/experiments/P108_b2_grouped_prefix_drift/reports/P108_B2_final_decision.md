# B2 工程裁决

**工程 CPU PASS。** 新入口保留 P107 的 B2 作为默认，把原配对静态 B0 作为回退，并提供请求取消、故障留痕、断点恢复、性能指标和冻结身份检查。正式环境可上线的判定仍需独立真实 GPU 验收。若另外批准，优先用一张卡做短窗测试 B0、B2、B2 恢复三路的请求级 logits 误差、C2/过滤支持、顺序、终态及身份配对，再测尾延迟；任何身份、支持、Token 或终态不一致即停止。

【证据】[工程接口](P108_B2_production_integration.md) · [正确性](P108_B2_correctness_validation.md) · [历史性能](P108_B2_performance_baseline.md)。
