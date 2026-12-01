# 数据、划分与冻结来源

【已直接核查】原 B 24,668 = 外部 train 21,680 + 外部 validation 1,141 + A 工程 train 重合 1,847；外部 22,821。无标签阶段只用 21,680，不重复纳入重合 A；条件微调使用 1,847 train、238 validation。A 的全部监督来源 2,141 = 1,903 train（含历史隔离 56）+ 238 validation。梯度从未访问 A 旧 test，CPU 仅核验 238 test 的 ID、源材料、CIF SHA 和字符串交集。沿用 P27 结构匹配审计。没有使用旧 Alex，标签仅用真实来源冻结工程形成能，局部编辑无需参考几何或 DFT。

各源 CSV 及 P43 事件归档与早期封存 SHA 匹配，在本轮重新构建训练 Token 范围并逐行确认原 ID。所有 SDPA forward 均使用外部 PAD attention 掩码。新颖性池取 B external train、A 既有 1,903 训练谱系的并集，覆盖本次条件训练与原 AR 历史起点。生成 roster 只借 A validation 晶系作分组，不用目标 CIF 或其质量来决定接受请求。

[实际数据清单](../manifests/data_receipt.json) · [输入 SHA](../manifests/source_identity.json) · [P27 源分组](../../P27_pretrain_transfer/reports/P27_pretraining_data_audit.md) · [生成锁](../manifests/generation_lock.json)
