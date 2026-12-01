# P39 EOS 状态机与模型身份

【已直接核查】P15 `State.ready(2)` 要求 phase 为 edge 且已覆盖节点数等于已声明节点数。`State.allowed(remaining,2)` 在这个条件下把 EOS 加入集合。C3 的原生图终止检查在本实验 C2 决策中不启用。覆盖完成与脱离未完成的 U/V/周期标签状态均为先决条件，仍可能有多分量、周期秩或重构问题。进入实验前另用官方 Strategy 4 验证 prefix 可解析和节点覆盖一致；要求 EOS 与至少一个非 EOS 在冻结最终概率分布中有正概率。

```mermaid
stateDiagram-v2
    [*] --> Header
    Header --> Atoms: 元素
    Atoms --> Atoms: 合法元素
    Atoms --> Second: 第一端点 U
    Edge --> Second: 合法第一端点 U
    Second --> Image: 合法第二端点 V
    Image --> Edge: 周期标签提交边和覆盖
    Edge --> End: EOS且完整节点覆盖
    End --> [*]
```

STOP 经冻结状态机提交 EOS 并结束，后续档案填充只用于 P28 固定长度解析。CONTINUE 第一步缩为非 EOS 的条件概率，再按原 C2 处理后续全部步。续写分支独立复制 KV bank、游标和 graph parser 状态。

P30 的训练 seed 为 42、43、44，三个任务共九权重，九个文件均按 P38 的冻结身份重核 SHA。Pilot 使用 seed 42 的三任务权重。目标为形成能 −1.0、带隙 2.0 和二者联合，七个晶系按同一模板，具体请求另表。模型、词表配置、训练来源、采样设置及所依赖的源码哈希全部可追溯。[九权重身份](../data/frozen_inputs.json) · [状态机基准](../../../p15_20261122/src/constraints.py) · [P30 mask](../../P30_constrained_curriculum/src/mask30.py) · [P33 缓存](../../P33_exact_speculative_decoding/src/cache33.py) · [P28 首 EOS](../../P28_fudge_mbr/src/readout28.py)
