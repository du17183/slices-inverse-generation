# P81 · 真实发布属性重接

P26 结构 B 集历史共 24,668 个代表，其中 1,847 个属于既有训练锚点，22,821 个属于外部 MP-20 训练结构。B 集的合同明确省去属性列以服务结构自监督，它的每条外部记录保留 CIF、官方来源行号和 SLICES，故可重接原始标签。恢复 22,821/22,821 形成能和 22,821/22,821 带隙。要求双属性完整造成的额外损失为 **0**。

流程为官方 train 的材料 ID 与 CIF SHA256 校验、P26 原生 SLICES 的哈希校验、验证历史锚点的双向 E3 映射和两项标签原值。24,668 条全部通过冻结 C2 的完整序列回放。另对 24 个外部 CIF 运行固定源码的 CPU 重编码，24/24 与先前的 SLICES 完全一致。一个原生例程打印线性独立 cocycle 基查找提示，实际重编码结果与校验均通过，保留日志。

三个外部候选与 P76-R D1 保护结构双向匹配，143 个组件的同版本源标签跨度超过冻结消歧门槛。全部拒绝训练，并留存保护对象与同组标签原值。24,522 个合格结构包含 22,675 个外部结构、1,847 个锚点。形成能和带隙都有官方 Materials Project DFT 衍生发布值。独立的性质计算 task ID、功能泛函、U 参数和能量修正明细未随源行发布，训练清单明确保留 `TASK_METHOD_UNVERIFIED`。没有用新 DFT、代理预测或跨发布版本填充。

第一次 CPU 连接错误读了结构 B 中历史锚点空白的 MaterialID，触发断言后未产出可训练快照。修正后通过 P26 A 的同一发布来源行、双向结构和标签等值证据绑定历史锚点。首次日志与实际脚本均保存。

[全量监督清单](../manifests/P81_supervised_data_manifest.csv) · [重接回执](../manifests/recovery_receipt.json) · [同组标签明细](../manifests/source_label_aliases.csv) · [保护结构](../manifests/protected_matches.csv) · [重编码记录](../manifests/representative_reencoding.json) · [首次失败](../logs/data_recovery_first_attempt.log) · [P26 合同](../../P26_dataset_reconstruction/data/admission_contract.json)。
