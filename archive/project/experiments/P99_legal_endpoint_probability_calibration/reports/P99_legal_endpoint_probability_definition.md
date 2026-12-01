# P99-B 合法端点的概率空间

以归档的 0 起始预测位置 t 为准。模型已消费 x₀,…,xₜ，预测真值 xₜ₊₁。第 j 个元素声明的位置 d(j)≤t 才能读；相比以目标位置编号的符号，等价于 d(j)<t_target。令 L 为历史原生 C2 的完整合法 Token 集合，A=L∩{STOI["0"],…,STOI["19"]}，N 为实际已声明节点槽。不能把 L、A 和 N 当成同一个集合。U 位置的 L 可能还允许元素声明或 EOS，V 位置通常只有端点。使用归档 C2 bitmask 的逐位置交叉核对，节点声明栈独立重放至已消费的位置。

令 p 为同一已训练模型的原始词表 softmax，b 为裸指针经槽位到数字词表推送后的概率，g 为归档 sigmoid Gate。合法端点质量 M=p(A)，词表条件概率 q_v(y)=p(y)/M。指针覆盖 C=b(A)，在 C>0 时 q_b(y)=b(y)/C，C=0 时计划回退到原词表。没有重分配给缺槽。原 PRA 混合分布 f=(1−g)p+gb。

【已直接核查】历史 `legal_mass` 是 f(L)（PRA 臂）或 p(L)（MLE/K2），以 Tensor 原始 logits 的温度 1 softmax 计算。在 PRA 臂，指针只支持数字槽，因此 b(L)=b(A)=C。归档给出：

```text
p(L) = [f(L) − g C] / (1 − g)
M    = p(L)                      if L = A
p(y) ≤ M ≤ p(L)                  if A ⊊ L and y∈A
q_v(y)=p(y)/M                    if M>0 and y∈A
```

【由数据推断】上述标量反解在浮点数误差内成立。检验 `1−g≥10⁻³`，记录任何容差内修正或排除。混合 L 内的非端点质量缺失，所以不会把 U 的完整 C2 质量代入 M。固定质量恒等式属于采样前的原始概率。后续 C2 条件化、温度、top‑k/top‑p 后的分布单独解释，不能将恒等式推广到这些重新归一化的阶段。

[已存字段和生成方式](../../P93_pra_k2_synergy_validation/src/diagnostics93.py:112) · [C2 位置及剩余预算](../../P82_large_scale_conditional_control_replication/src/diagnose82.py:24) · [PRA 概率](../../P92_structured_transformer_architecture/src/models92.py:169)
