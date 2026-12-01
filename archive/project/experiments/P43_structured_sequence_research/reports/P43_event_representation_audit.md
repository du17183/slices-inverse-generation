# P43 SLICES 事件表示审计

**【已直接核查】2,141/2,141 条监督来源序列逐 Token ID 回环，并与 P18 真实增量解析器的角色逐位置对齐。B 的 24,668 条也全部通过 Token 回环。** 原有词表、C0/C2 实现、历史输入文件及权重均按只读源使用。此次使用工程复现的 SLICES v4.0.2（94ef8e079b69c37138159805e3c701b8df87a5d7）183 词和 415 位槽点，范围限于已有认证数据和 tokenizer。

## 数据口径

| 来源 | 组数 | 本轮用途 |
| --- | ---: | --- |
| P26 A 原训练 | 1,903 | 1,847 已批准监督训练，另 56 个历史隔离组仅静态解析核查 |
| P26 A 验证 | 238 | 事件回环及两个探针的支持性验证 |
| P27 B 外部训练 | 21,680 | 保持历史分组，固定散列选 8,192 组拟合探针 |
| P27 B 外部验证 | 1,141 | 预注册主评估 |
| P27 B 与监督 A 重合 | 1,847 | 无标签 B 的组成部分，只作静态事件与腐蚀构造 |

B 的 24,668 = 21,680 + 1,141 + 1,847。额外的 MP-20 22,821 = 21,680 + 1,141。形成能与带隙共用这批结构身份，标签列分别使用。P27 分组和隔离按既有清单保持，旧 Alex 与 Test 不进入本实验。原始证据见 [P26 A 清单](../../P26_dataset_reconstruction/reports/P26_dataset_A_manifest.csv)、[P26 B 清单](../../P26_dataset_reconstruction/reports/P26_dataset_B_manifest.csv)、[P27 数据分组](../../P27_pretrain_transfer/data_manifest/)、[源文件 SHA](../manifests/source_manifest.csv)。

## 真实语法边界

| 原生位置 | 事件 | 目标跨度 | 完成时状态 |
| --- | --- | --- | --- |
| 初始 `>` | BOS 控制符 | 仅输入 | 初始化 HEADER |
| 晶系串中的原词元 | HEADER | 1 | 沿原 header trie 前进 |
| 元素符号 | NODE | 1 | 声明一个节点，ID 由元素出现顺序分发 |
| 第一端点 | EDGE.Payload.U | 3 槽中第 1 槽 | 只记录 U |
| 第二端点 | EDGE.Payload.V | 3 槽中第 2 槽 | 只记录 U、V |
| 周期标签 | EDGE.Payload.period | 3 槽中第 3 槽 | 一枚完整三符号周期词，解析 o/+/- 后更新边与覆盖 |
| 首个 `<` | EOS | 1 | 满足 C2 覆盖终止合同才结束，PAD 不作目标 |

【已直接核查】两个端点各用一个词元，编号 10 及以上也以整词进入 tokenizer。周期标签由一个词元承载三个坐标分量。P18 的 `PrefixGraph.feed` 在 `image` 阶段调用 `commit`，早于该位置时只留部分端点。P15 的 `State` 维护图词法和 EOS，P30 的 `allowed_ids` 按原候选预算生成 C2 合法集合。P43 保留已排序的原始跨度，而得到的事件不重排、不去重；重复边的原始出现仍可恢复。源位置 [P18 prefix_graph.py 30–146](../../P18_graph_attention_cpu/src/prefix_graph.py#L30)、[P15 constraints.py 72–172](../../../p15_20261122/src/constraints.py#L72)、[P30 mask30.py 63](../../P30_constrained_curriculum/src/mask30.py#L63)。

事件数组的每项包含事件 ID、类型、半开跨度起止、原 ID 数组、Payload、事件前状态、完成后状态、下一事件索引；完整序列另有组身份与原 Token ID。跨度以 BOS 为原序列的 0 号位置；事件 0 在 BOS 之后。下一事件索引是存档连接，预测时只使用事件起始前的状态，不读取该索引或原序列长度。事件记录中的去重计数只作图状态，原文重复项仍保留。[词表和字段定义](../manifests/event_vocabulary.json) [提取脚本](../scripts/event43.py)。

覆盖包括边交换、反向表示、重复边、真实多位数端点、EOS 及其后的内容、缺边、错误端点与未知 ID。未来边重排保持已提交的相同前缀状态。最终运行没有丢弃任何输入；第一次开发运行的断言误把已完成边边界当成待提交时期，已修正测试并完整重跑，旧日志保留。整条回环表示保真只涉及 Token 和解析状态，没有进行新 CIF 生成。[事件清单](../manifests/event_manifest.csv) [负例及边界](../processed/roundtrip_results/special_cases.json) [首次日志](../logs/event_initial_boundary_test.log)。

## 组隔离的范围

【已直接核查】P27 外部训练/验证按 Crystal Group 的散列分割，使用还原组成索引筛查同构结构，并未采用元素配方全留出。封存 CPU 合同中“组成级数据隔离”应以 P27 实际分组为准，原合同不改。用节点声明的最简整数计数重算，B 外部验证的 1,141 组有 173 组与全量外部训练同约化组成，95 组与本轮 8,192 个拟合组同约化组成。现有区间仅估计同分布晶体组的误差，化学族外推需另行验证。[P27 数据审计](../../P27_pretrain_transfer/reports/P27_pretraining_data_audit.md) [成分交集](../manifests/formula_overlap.json)。
