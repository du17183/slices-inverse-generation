# 信息边界

Train、Validation、Test 分组在锁中保留，旧周期图轨道不跨分割。次数规则、RCM、谱序、边搜索及参数在所有 Evaluation 前固定。测试图只用来审计该已冻结编码规则。没有实际模型训练或推理，因此无生成端信息可用于排序。预算准入计划中的解码器只提供生成 Prefix 和既有条件，不接入 NRLS Graph 对象、CIF 或真实未来边。

[逐组分割](../manifests/split_groups.json) · [预注册](P67_preregistered_analysis.md)
