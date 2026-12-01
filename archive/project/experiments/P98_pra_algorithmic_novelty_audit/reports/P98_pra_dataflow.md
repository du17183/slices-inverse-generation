# P98-A 全序列和增量数据流

```mermaid
flowchart TD
    X["已消费 SLICES 前缀和属性、晶系条件"] --> H["双因果流 → 合并和 LayerNorm"]
    X --> S["前缀语法状态和已声明节点"]
    H --> V["183 词表 logits"]
    H --> Q["当前状态投影 Q"]
    H --> K["声明时投影键；增量写入对应节点槽"]
    S --> A["仅有效 U/V 位置，屏蔽不可见键"]
    Q --> A
    K --> A
    A --> F["按节点号推送到数字词表槽"]
    H --> G["按位置的标量 Gate"]
    G --> F
    V --> F
    F --> L["Teacher forcing CE 或 C2 → 采样"]
    L --> X
    H --> M["K2 辅助预测，仅训练"]
```

【已直接核查】在教师前缀里一次取 20 个声明槽，在每个位置重新屏蔽未来节点。在增量前缀里先沿原 Transformer KV Cache 计算当前状态，再按本 token 把合法声明写入 [B,20,96] key cache，最后读取上一阶段累计语法状态和当前槽。读取同一个节点的键不会更新它。Cache 与状态只作用于当前请求批。训练辅助头以 `ln_f` 而非 Pointer 输出接线，训练反传共享主干；正式自回归不计算 K2 辅助头。

【已直接核查】`StructuredCache.streams` 在位置零（条件 token 的内部槽）旁路 Pointer；第一个可调节点槽在元素已消费后可被引用。周期标签预测以及 EOS 作为已消费输入后均不经过 Pointer。EOS 作为候选输出在 U 位可能仍有词表质量；合法停止由采样器决定。

[缓存与增量状态](../../P92_structured_transformer_architecture/src/models92.py:288) · [双训练分支](../../P93_pra_k2_synergy_validation/src/combination.py:16) · [P93 因果及缓存回归](../../P93_pra_k2_synergy_validation/reports/P93_architecture_and_causality_validation.md)
