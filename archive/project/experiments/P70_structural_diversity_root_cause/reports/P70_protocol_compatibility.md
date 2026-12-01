# P30-A 配对、模型与评价口径

【已直接核查】300 个请求对，三任务各 100。27 个同 RNG 批，9 个 Checkpoint 实际 SHA 对齐，600 个原始 tape 与配置逐条核对。字段无不匹配。共同温度 0.9、top-k 50、top-p 0.9、时间窗 415，相同目标属性与晶系、Tokenizer、CIF 和 E3 匹配器。

C2 可以改变同一个随机流下生成的轨迹和通过验证的样本构成。只能把效果归于这一整个解码对照。配对本身不固定终态材料。

[配对表](../manifests/P30_request_pairing.csv) · [权重与批次身份](../source_audit/runtime_checkpoint_identity.csv)
