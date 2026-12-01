# P100-A 真实 C2 概率流

【已直接核查】P93/P97 的 C2 通过 P86 批入口和 P30 采样链。P92 的 Pointer.combine 在模型内部先输出混合 logits。采样器取最后位置 logits 并除以 temperature（0.9），随后将 C2 非法位置置为 −∞，再执行 top‑k=50 与 top‑p=0.9，最后 softmax 与 multinomial。Top‑p 内部在截断前按候选重新算 softmax，用于累计质量。历史 415 窗口，C2 的合法支持由同一 Prefix/Masks 计算。

```mermaid
flowchart LR
  A["原词表 logits z"] --> F["PRA 融合，若启用"]
  K["已声明节点指针和 Gate"] --> F
  F --> T["温度 z/T"]
  T --> C["C2 掩码：非法词 −∞"]
  C --> K2["Top-k 与 Top-p 截断"]
  K2 --> S["Softmax 重新归一化并采样"]
```

令 A 为合法数字端点，L 为全部合法词，p(v)=M q(v) 对 v∈A。若 L=A，softmax 之后每个端点概率为 `q(v)^(1/T) / Σ_{u∈A} q(u)^(1/T)`。因子 `M^(1/T)` 消去。对端点共同缩放也不会改变 top‑k 排名或 top‑p 的温度后累计质量。若 L 含其他角色（例如 U 期间继续声明元素或允许 EOS），M 与非端点质量之比影响竞争，不能套用抵消结论。原 PRA 融合仍可能改变 q，本轮评价其端点内排序。固定 M 是诊断和分配合同，不把 M 保持本身视为生成增益。

【已直接核查】独立测试每臂 16,042 个端点位置，其中 12,333 个位置完整合法集合等于数字端点，3,709 个 U 位置另有合法非端点。所有 V（8,021 个）都是只允许端点。 [逐位置原始 C2 掩码](../manifests/C2_mask_receipt.json)

[实际采样源码](../../P30_constrained_curriculum/src/sample30.py:29) · [PRA 融合](../../P92_structured_transformer_architecture/src/models92.py:169) · [合法集合](../../P30_constrained_curriculum/src/mask30.py:63) · [P99 U/V 证据](../../P99_legal_endpoint_probability_calibration/reports/P99_legal_mass_distribution.md)
