# vLLM 源码与接口可行性

核查日期 2026-11-30。P107 当时无公开引擎安装、没有直接 kernel 比较。P108 阅读官方论文和接口文档，执行验证为本地 P107 派生入口。

| 议题 | 本地 B2 | ORCA / vLLM | 对接要求 |
|---|---|---|---|
| 连续批 | 20 resident，FIFO/迭代级补入 | ORCA 迭代调度与 selective batching。vLLM 在 Token 预算下管理进行中请求 | 核验同一请求的 EOS、退出和同一 Token 位置 RNG |
| K/V | 固定槽存储，按每行绝对位置 gather 已写 K/V，混龄批需 mask | PagedAttention 将请求映射到非连续物理 KV 块，动态分配/复用 | 将两个条件流和位置布局适配分页 backend，验证所有层的写入、重用、撤回 |
| Prefill | 每次补入针对短属性和晶系前缀，共用 P107 条件前置逻辑 | vLLM 支持 chunked prefill 与 decode 同调度，需配置 Token 预算 | 当前短前缀的预期收益未知，条件 prefill 对 KV 和位置必须严格相同 |
| C2 | 增量 Python parser，应用动态合法集合后走固定过滤和私有 RNG | vLLM V1 logits processor 按 batch 更新状态，接口可观察加入、移除和移动 | 使用 Request ID 保留 parser 和相同应用顺序。默认采样器、空集哨兵和 RNG 不能默认视为等价 |
| 模型 | MatterGPT FP32 两段 KV 和数值条件/晶系流，封存 183 vocab | vLLM 新模型须适配执行与加载接口 | 需独立模型执行适配、checkpoint 形状和 tokenizer 合同、同请求复验 |

【由数据推断】C2 的动态状态可以用 processor 生命周期事件表示。现有证据不支持直接用通用 vLLM 入口替换 P107 的模型调用或采样实现。先保留本地 B2。只有在线流量和 profiling 证明 KV 索引搬运或并发成为主要瓶颈，才有理由另行投入分页。原理和接口见 [ORCA](https://www.usenix.org/conference/osdi22/presentation/yu) · [PagedAttention](https://arxiv.org/abs/2309.06180) · [vLLM 自定义 logits](https://docs.vllm.ai/en/stable/features/custom_logitsprocs/) · [vLLM 优化](https://docs.vllm.ai/en/latest/configuration/optimization/) · [vLLM 模型迁移](https://docs.vllm.ai/en/latest/contributing/model/basic/)。
