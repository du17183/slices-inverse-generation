# SLICES MDLM 的实现

独立 `src/mdlm60.py` 实现 6 层 256 宽、4 头双向 Transformer（5,006,336 参数）。用 PyTorch SDPA、预归一化、绝对位置参数、随机初始化。训练没有使用因果 MatterGPT 权重，SDPA 明确 `is_causal=False`，padding 被排除。训练目标、噪声和后验以 MDLM 源实现函数为参照。P60 的网络、语料、只固定边事件的位置及条件头是移植设置，没有比较官方文本语言困惑度。没有引入 GenMol 的置信度步进或任何早期属性/图约束引导。

无标签阶段不调用连续条件头，条件阶段接收标准化形成能标量，晶系由保持的 header 和同条件初值传入。验证按各阶段的隔离分组。工程通过后完成真训练、checkpoint、采样、CIF 重构。

[核心实现](../src/mdlm60.py) · [训练代码](../src/train60.py) · [预设资源上限](../configs/benchmark.json) · [官方数值合同](../tests/test_contract.py)
