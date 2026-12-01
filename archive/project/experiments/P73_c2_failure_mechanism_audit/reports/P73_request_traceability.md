# 请求和端点的可追溯性

【已直接核查】所有 1,500 个 Request ID 两臂各出现一次。批 RNG 由组共享，135 个组分别持有一个种子。配对两臂的条件顺序、晶系、训练种子、批种子及权重一致，自然轨道前缀为空。四类结局全部进入分母。

目标条件按冻结代码写入浮点向量并按固定晶系 one-hot 编码。全部目标值处在对应晶系训练集逐属性最小值和最大值内。该检查未验证联合分布覆盖。C2 Replay 保存 Token 序号、已有有向边记录、路由、已覆盖节点、合法集合及 EOS。失败日志索引与来源路径均可回查。

[条件入口](../../../p15_20261122/src/infer.py#L58) · [训练标签范围](../source_audit/training_label_ranges.json) · [原始 Token](../manifests/C0_C2_original_generation.jsonl.gz) · [原始状态](../manifests/C0_C2_original_outcomes.jsonl.gz) · [CIF 索引](../manifests/CIF_index.json) · [逐请求归因](P73_per_request_failure_attribution.csv)
