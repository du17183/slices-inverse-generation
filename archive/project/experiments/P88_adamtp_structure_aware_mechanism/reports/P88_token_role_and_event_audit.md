# 结构角色、事件与因果边界

已解析 D20000 的 **20000/20000** 条。窗口最长 415 个 NTP 位置，原始冻结数据保存 BOS 与 EOS。每个 SLICES 头部依官方序列解析，节点声明使用元素 Token，边的两端与三轴标签占三个模型 Token。Parser 解析出的端点值和三轴符号逐项与 Tokenizer 核对。

保存固定哈希抽取的 **250** 条人工可读审计。每条包含原文、逐 Token 角色、事件编号、EOS 和 padding。全量角色重新对照冻结训练标签。这个核查没有独立人工标注者。保留未知角色和解析错误分类，本批未知 0 条。

CPU 受测真实批 6 组，控制掩码重放、原生损失和受测梯度逐位通过。修改未来周期标签的 20 条反事实在修改到达前得到相同前缀状态和评分。事件、配额及评分只传给用于计算 CE 的标签掩码。网络仍接收冻结 Token、形成能及晶系条件。

[角色 Parquet](../manifests/P88_token_role_manifest.parquet) · [事件 Parquet](../manifests/P88_structural_event_manifest.parquet) · [250 条可读审计](../manifests/P88_human_readable_event_audit.csv) · [评分数组](../manifests/P88_event_arrays.npz)。
