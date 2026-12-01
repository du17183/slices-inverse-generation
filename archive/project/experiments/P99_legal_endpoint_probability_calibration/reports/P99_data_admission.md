# P99-A 数据准入

**LEVEL C — BLOCKED_INSUFFICIENT_HISTORICAL_LOGITS。** P99 的 A/B 都要求原词表 logits。P93 有真实概率分量，按本合同仍为 C。归档支持部分标量与裸指针统计，准入级别未因标量可恢复而提高。

## 表一 数据准入

| 数据 | P92 | P93 | P97 | 可用范围 |
| --- | --- | --- | --- | --- |
| Vocabulary Logits/完整概率 | 无 | 无；off_probability 仅真值 | 无 | 不进入 A/B |
| Pointer Scores / Q、K 张量 | 无 | 原保存器前向中计算，未序列化；仅范数、余弦 | 无 | 不能还原原始点积分数；概率可用 |
| Pointer Distribution | 9201 PRA 归档位于 P93 | PRA 两臂全 20 槽 | 无 | 可直接限制到合法槽 |
| Fusion Gate | 9201 PRA 归档位于 P93 | PRA 两臂逐位置的 sigmoid 后标量 | 无 | 同权重标量身份可核对 |
| Fusion Logits/完整融合概率 | 无 | 无；有真值、全 C2 质量、排名/命中摘要 | 无 | 可复算已存 Top‑1 及总量；完整融合与 Top‑k 不补 |
| Node ID / Token ID / Decl / 位置 | 归档可用 | 已逐位置核验 | 无逐位置 | 同 Seed 同结构位置对齐 |
| C2 Legal Set / Prefix | 9201 同合同 | 183 维原生合法掩码及语料因果前缀可用 | 生成有请求与条件记录，未见同位置掩码与分布 | 非自由生成逐位置 |
| Request ID / Training Seed | 有结构 group ID + Seed | 有结构 group ID + Seed | 有条件换位置组及正式生成 ID | 不会按生成 ID 错接教师前缀 |

| Seed | 唯一结构组/该 Seed | 端点/每臂 | 模型臂 |
| --- | --- | --- | --- |
| 9201 | 128 | 10258 | 3 |
| 9301 | 128 | 10398 | 4 |
| 9302 | 128 | 10542 | 4 |
| 9303 | 128 | 10636 | 4 |

【已直接核查】15 份 NPZ 对照其 sidecar 与父级冻结 SHA256，核对 P92/P93 的 checkpoint 文件字节和选择清单。P97 的 12 份条件置换 JSON 均核对同一个权重 SHA，分别保存 238 validation＋238 test 的分角色计数、NLL 和 Top‑1 汇总。P97 保留结构组及生成请求记录，两套 ID 用途不同，不能把 P93 的温度 1 教师前缀当成 P97 四目标自由生成时的逐位置观测。无缺位、重复或乱序的 U/V 记录。归档 mtime 不是历史模型调用的精确 UTC。

【未找到范围】逐份检索 P92/P93/P97 的封存路径清单，查找 logits、pointer、gate 与 .npz/.npy/.safetensors/.h5/.pt；逐个读取命中的 NPZ 字段名，核对 P92 heldout、P93 diagnostics93、P97 swap97 写出位置。P92 原 heldout 以统计 JSON 存档，P97 的 bootstrap 文件为匹配统计，不是模型输出。Checkpoint 没有反序列化。文件范围、匹配数、字段和 SHA 分别保留。P98 将机制对照命名为 P98_mechanism_novelty_comparison.md，本轮读的是实际存档。

[原始输入 SHA](../manifests/input_sha256.csv) · [数据清点 CSV](P99_offline_artifact_inventory.csv) · [检索证据](../manifests/archive_search_evidence.json) · [机器判定](../manifests/admission.json)
