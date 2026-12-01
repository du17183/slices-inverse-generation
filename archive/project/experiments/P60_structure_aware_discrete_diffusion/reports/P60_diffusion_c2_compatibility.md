# C2 与非因果扩散接线

C2 的 Prefix 状态和闭合预算只用于原本的因果生成端，扩散采样每步允许多位置非顺序恢复，未调用 C2 在含 MASK 的 prefix 上做禁止或推断。结束后从 BOS 重放冻结 P43 parser 与 P30 `Masks.allowed_ids`，再走同一个 P14 SLI2Cry CPU 实现（原生图、GFN-FF、NequIP 后端、合理性）。B2 从最后 k 边所在位置前的已提交前缀开始按相同 C2 续写，保前缀，不能访问后缀，计入缓存 prefill 成本。

新方案失败可保留共同 B0 原结构，整个部署池集合去重。没有把回退行标记扩散成功。没有隐式重采样，不将 C2 验收与结构真实重构混为一谈。

[原生 C2](../../P30_constrained_curriculum/src/mask30.py) · [采样与检查](../src/generate60.py) · [固定评价](../src/reconstruct60.py)
