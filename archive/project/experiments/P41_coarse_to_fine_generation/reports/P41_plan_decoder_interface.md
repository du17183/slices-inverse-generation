# P41 MatterGPT 计划接入与 M0 CPU 预检

**M0 CPU 接口通过，生成准入失败。** 原生冻结权重在属性流用 Linear(1,512) 把 eV/atom 变成一个前插向量，在晶系流用 Linear(7,512)。模型类可按训练配置建立不同属性维数，现有 checkpoint 无计划维度或可读的 plan 专用 Token。改变输入维度、借用合法 SLICES Token 或额外前插都改变概率模型或 cache 位置。多属性接口的存在不能证明现有权重理解节点数与边密度。

| 接口 | 审计结论 |
|---|---|
| M0，计划调整合法 Token 的 logit | 原 LM 与 C2 法域保持。加入独立只读势差接口，0 强度、无计划走原数据指针；允许变化的是已合法候选的采样概率 |
| M1，额外计划前缀 | 无原生计划词表与已训练位置，需要适配训练与 cache 审核 |
| M2，计划隐藏向量 | 可设计零起点、冻结主干的小适配器，必须训练新映射并做因果等价。本轮只做可行性 |
| KV Cache／C0 | 原始属性、晶系状态走冻结前缀。新 CPU 模块不写 cache，C0 维持 P28 首 EOS 读出 |

完整事件提交才更新 N/E。M0 节点项可改变节点声明与边起始的对比；边的 u、v Token 不预支边数。处于 image 阶段时，每种合法 Δ 都提交一条边，偏差变化对所有合法 Δ 相同，softmax 前消掉共同平移，因此移动概率为 0。显式终止势只在已经合法的 EOS 上调整同候选概率。该形式没有重排不同周期连边的能力，不能宣称完整条件 Transformer。Top-k/p 可按变化后概率改变实际截断集，C2 合法集始终相同。规则与 λ=.75 在数据结果前锁定。 [势差实现](../src/plan_decode41.py) · [历史模型接口](../../../repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/model.py#L268-L328) · [冻结 C2 和 checkpoint](../config/c2_and_weight_lock.json)

CPU 在 238 组、34152 个真实前缀检验快掩码与历史慢实现的合法集一致、未更改 logits 输入、无多 RNG/forward、原始 EOS 条件保持。第二端点和周期标签的 C2 条件 logp 差为 0.0。合规不同移位次数和审计日志均保存。 [合同](../data/m0_contract.json) · [单测](../src/test_plan_decode41.py) · [故障日志保留](../logs/m0_initial_grammar_test.log)
