# P44 新颖性核查

【已直接核查】2026-11-23 复查论文原文和 P43 已封存的开源清单。D3 保留原因果模型，通过完整节点声明、完整周期边三元组改变遮蔽单元与联合缺失布局。已有结构遮蔽、去噪预训练和因果补全先例均应引用。

| 方法 | 原论文机制与 P44 对应关系 |
| --- | --- |
| BART / Structured DAE | 双向编码经多种噪声扰动的文本，自回归解码全目标。P44 仅恢复隐去事件并保持 Decoder-only。 [BART](https://aclanthology.org/2020.acl-main.703/) |
| T5 Span Corruption | 以 sentinel 指代连续 span，使用 seq2seq 预测掉落区段。相同 K 的 M1 保留这个普通跨度思想。 [T5](https://jmlr.org/papers/v21/20-074.html) |
| MASS | Encoder–decoder 遮盖连续区段并预测该段，ICML 2019。P44 保留了因果条件接口。 [MASS](https://proceedings.mlr.press/v97/song19d.html) |
| MLM/BERT | 双向上下文上恢复被遮 token，常直接预测各标记位置。D3 的答案按真原序分段因果预测。 [BERT](https://arxiv.org/abs/1810.04805) |
| GraphMAE 图去噪 | GNN 重建被遮图节点特征；监督对象与消息传递拓扑不同。 [GraphMAE](https://arxiv.org/abs/2205.10803) |
| Molecular Graph Denoising | 基于分子 motif 和图结构的掩码或重建已经存在，近年的系统比较专门测试结构化掩码；P44 仅针对序列中的周期边和节点。 [MGSSL](https://proceedings.neurips.cc/paper_files/paper/2021/hash/85267d349a5e647ff0a9edcb5ffd1e02-Abstract.html) · [掩码系统研究](https://arxiv.org/abs/2512.07064) |
| Event-level Denoising | 多字段一起消失已是已有结构化自监督思路；不能宣称首次使用完整事件。P44 没有新事件 Transformer。 [P43 文献与仓库](../../P43_structured_sequence_research/reports/P43_literature_and_open_source_audit.md) |
| Grammar-aware Pretraining | 一些工作通过结构线索构造 token 或句子顺序训练；D3 的对齐来自确定的原生 SLICES parser。 [StructBERT](https://arxiv.org/abs/1908.04577) |
| Autoregressive Denoising | 参考 InCoder 将缺失答案后置，原 causal mask 保持。此次以既有 EOS 作为提示分隔，保留 183 词。 [InCoder](https://arxiv.org/abs/2204.05999) |

【由数据推断】D3 直接使用 SLICES 语法字段的完整性。它未编码跨边依赖，也未加入图注意力，这一点与没有进入 P44 的 D5 区分。即便下游指标变好，也需要使普通 mask 与 D3 的间隔、位置分布、遮盖角色配平才能区分“完整事件”与“布局”解释。可迁移的抽象是“用真实 parser 的可逆事件边界定义等预算 causal infill”。完整事件遮蔽作为预训练数据构造，能与 C2 的推理态合法支持集分别关闭。相对于 C2 或 P27 的额外价值由实际同条件验证和生成对照决定；只获去噪恢复 NLL，论文可以报告语法感知自监督迁移的探索试验，并保留阴性结果。
