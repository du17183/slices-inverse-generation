# P43｜20 个候选的量化排序

【主观估计】沿用户六项权重，分别赋予算法属性/开源便利/算力实现/独立性/可量化/答辩 25/20/20/15/15/5 的上限。同分时可量化分高者先，仍同分按 ID。仅排序价值，不覆盖实际放行。GPU 时为候选小规模适配单线，正式对照另计。每张卡链接对应已浏览的论文/仓库，训练与权重可得性取同源核查条目。

| 排名 | 候选 | 分项 | 总分 | 可执行最小改动与权重复用 | 首检 GPU·h | 基线或消融 | 否决风险/停止规则 |
| ---: | --- | --- | ---: | --- | ---: | --- | --- |
| 1 | B09 Complete Event Masking · [L11](P43_literature_and_open_source_audit.md) / [L09](P43_literature_and_open_source_audit.md) | 24,18,19,13,15,5 | 94 | 遮完整 EDGE 及少量 NODE，原位恢复；是，增加位置适配 | 0.15–0.40 | D2 等 K、D0 等时间 | 生成双解码门失败或几何降 |
| 2 | B12 Graph-dependent Event Recovery · [L14](P43_literature_and_open_source_audit.md) / [L11](P43_literature_and_open_source_audit.md) | 24,17,17,14,15,5 | 92 | 真实锚点邻域优先遮挡并补满 K；是，沿用 B09 的适配 | 0.18–0.55 | 同度、同可见布局的错配邻域 | 同布局控制消除增量 |
| 3 | B14 Masked Edge Event Modeling · [L14](P43_literature_and_open_source_audit.md) / [L09](P43_literature_and_open_source_audit.md) | 22,17,19,11,15,5 | 89 | 仅遮 U/V/period 整边，不遮节点；是，沿用 B09 | 0.12–0.35 | B09 节点可选、等有效监督 | 只依赖节点可见捷径 |
| 4 | B11 Structure-aware Denoising · [L14](P43_literature_and_open_source_audit.md) / [L13](P43_literature_and_open_source_audit.md) | 24,16,16,13,14,5 | 88 | 按可见边到隐藏节点的参与程度分层遮盖；是，沿用因果答案头 | 0.18–0.55 | 依赖层级打乱、间隔匹配 | C0/C2 不迁移 |
| 5 | A02 Hierarchical Event + Token Decoder · [L02](P43_literature_and_open_source_audit.md) / [L04](P43_literature_and_open_source_audit.md) | 25,15,12,14,14,5 | 85 | 全局更新每事件一次，局部递归三个原词元；部分，事件主干和头新增 | 0.35–1.0 | 等参数平坦和等步数固定分块 | 本轮事件预测主门未过，先不训练 |
| 6 | B15 Multi-task Event Denoising · [L09](P43_literature_and_open_source_audit.md) / [L11](P43_literature_and_open_source_audit.md) | 22,17,14,11,14,5 | 83 | 共享串因果主干，固定 MLE/事件恢复混合量；是，新增任务指示适配 | 0.25–0.75 | D0 以及单 D3，各自等 Token | 只改善恢复不改善生成 |
| 7 | C17 Prefix-conditioned Event Prediction · [L03](P43_literature_and_open_source_audit.md) / [L11](P43_literature_and_open_source_audit.md) | 22,17,17,9,13,4 | 82 | 只读已完成事件并预测类型及欠缺长度；是，边界读出 | 0.10–0.30 | 同信息词元边缘分布和位置先验 | 无同信息或类型校准增量 |
| 8 | A05 Grammar-aware Event Transformer · [L01](P43_literature_and_open_source_audit.md) / [L16](P43_literature_and_open_source_audit.md) | 24,14,13,13,13,4 | 81 | 事件主干另编码已提交状态；C2 合法集固定；部分，新增全局和状态投影 | 0.35–1.0 | A2 关闭状态输入；P18 图特征消融 | 仅相当于更强 C2 掩码 |
| 9 | A01 Event-level Autoregressive Transformer · [L01](P43_literature_and_open_source_audit.md) / [L03](P43_literature_and_open_source_audit.md) | 24,14,12,13,13,4 | 80 | 完整事件作为主干隐状态单位，类型和槽位联合损失；部分，类型输出和事件位置新增 | 0.35–1.0 | A0/A4，类型基率和完整 Payload 都比 | 真前缀优势无法迁移到完整事件 |
| 10 | B10 Event Span Corruption · [L09](P43_literature_and_open_source_audit.md) / [L10](P43_literature_and_open_source_audit.md) | 22,18,17,9,10,4 | 80 | 在完整事件边界上选择连续 K 个词元；是，B09 打包 | 0.12–0.35 | D2 原连续跨度 | 本轮 gate FAIL |
| 11 | A03 Event Planner + Frozen MatterGPT · [L03](P43_literature_and_open_source_audit.md) / [L02](P43_literature_and_open_source_audit.md) | 22,15,17,8,12,4 | 78 | 旧边界隐藏态旁路 Planner，与旧 Payload 共用；是，Planner 新增 | 0.10–0.35 | 平坦分组权重与相同 forward | A3 只重加权时等价，本轮不放行 |
| 12 | A06 Event-conditioned Autoregressive Generation · [L11](P43_literature_and_open_source_audit.md) / [L02](P43_literature_and_open_source_audit.md) | 23,14,13,10,13,4 | 77 | 上一已提交事件的类型/内容投影进原 next-token；原主干加可关闭适配 | 0.20–0.60 | 等参适配、词元位置嵌入 | C2 增量不超过普通适配 |
| 13 | A08 Event Sequence Modeling · [L03](P43_literature_and_open_source_audit.md) / [L02](P43_literature_and_open_source_audit.md) | 21,14,17,8,12,4 | 76 | 冻结原图前缀，事件缓存预测跨边转移；压缩缓存新建，原头可并存 | 0.15–0.45 | 纯转移词频、局部上下文长度匹配 | 阶段读出易但完整边不增 |
| 14 | A04 Coarse-to-fine Event Generation · [L05](P43_literature_and_open_source_audit.md) / [L06](P43_literature_and_open_source_audit.md) | 24,13,10,11,12,4 | 74 | 逐段生成真实事件槽位的局部粗状态后精化；部分，重新分层训练 | 0.45–1.5 | 同预算 A2；禁用 P41 的节点数/密度先验 | 退化为已 STOP 的 P41 两变量 |
| 15 | A07 Hierarchical Token Prediction · [L04](P43_literature_and_open_source_audit.md) / [L02](P43_literature_and_open_source_audit.md) | 22,14,13,8,12,4 | 73 | 类型分类和类型内 Token 头，保留原词位；保留 183 输出，类型投影新 | 0.15–0.45 | P35/H4、A1 重加权对照 | 复现平坦表达或降端点精度 |
| 16 | B13 Event Order Recovery · [L11](P43_literature_and_open_source_audit.md) / [L13](P43_literature_and_open_source_audit.md) | 22,15,15,7,9,4 | 72 | 给一组完整边复原存档顺序；可复用主干与原 head | 0.12–0.40 | 等价图正确性和原串 exact 分开 | 合法顺序不唯一，不能以此当图能力 |
| 17 | B16 Event-to-Token Reconstruction · [L07](P43_literature_and_open_source_audit.md) / [L06](P43_literature_and_open_source_audit.md) | 19,14,17,7,10,4 | 71 | 已见事件状态作为源，恢复原词；维度同则复用头 | 0.10–0.25 | 确定性序列化器为上界 | 完整 Payload 时属平凡恒等 |
| 18 | C18 Grammar-aware Curriculum Learning · [L03](P43_literature_and_open_source_audit.md) / [L09](P43_literature_and_open_source_audit.md) | 20,14,14,6,11,4 | 69 | 训练后期逐步增加事件级破坏；原模型可加载 | 0.21–0.7 | P24/P30 难度排序控制、等曝光 | 等计数收益消失即停 |
| 19 | C20 Event-level Knowledge Transfer · [L11](P43_literature_and_open_source_audit.md) / [L02](P43_literature_and_open_source_audit.md) | 21,13,12,7,11,3 | 67 | 从教师的边界或完整边条件分布迁移；原模型加新桥接投影 | 0.30–1.0 | 同 teacher budget、P36/P37 KD 控制 | 结构吞吐无增或重复已有蒸馏 |
| 20 | C19 Structured Sequence Contrastive Learning · [L14](P43_literature_and_open_source_audit.md) / [L07](P43_literature_and_open_source_audit.md) | 21,12,12,5,10,3 | 63 | 同图等价事件视图做对比，仍保留因果主干；需新投影头，旧权重可载入 | 0.25–1.0 | P20/P29 的等曝光序列增强 | 复现已 STOP 的 P20 或几何新颖性退化 |

## 前五名的取舍

1. **B09 完整事件遮蔽。** InCoder 的因果重排能复用当前双流解码器，T5 用来提供跨度控制。CPU 主结果 ΔNLL −0.2803 nat、完整边 +6.15 pp。只改掩码分组，保留原词表，以 A 支持集只做复核。P44 比较等预算 D0、D2 与布局控制，失败即停止。

2. **B12 图依赖恢复。** GraphMAE 的图遮蔽启发锚点边，但生成器只使用因果前缀。先作为 B09 的单一消融，遮盖带来的 layout 聚束需与真实图依赖剥离。D5 NLL 低于 D3，完整边恢复低于 D3。未通过匹配邻域消融不能独立放行。

3. **B14 整边行为。** 一次隐藏两个端点与周期标签，可直接解释完整三元组恢复。禁止利用隐藏元素/端点真值做配置。与 B09 比较取消节点遮蔽是否更稳，收益相同则保留一条方法。

4. **B11 结构依赖分级遮蔽。** 补查模型是使用端点邻域还是缺失位置相关性。测试匹配间隔下的边恢复、长序列和 EOS；把事件波及范围的规则作为掩码消融，避免作为独立论文点。

5. **A02 全局事件 + 局部词元双层。** BLT/MEGABYTE 的层次模型提供对照；真实 SLICES 事件对应不同槽长，原 head 仅用在低层。若继续，先证明对同支持、同参数平坦模型的联合收益。本轮 A 主门 FAIL，停止进入训练。

B09/B12/B14/B11 都属于一种训练机制的控制或替代，不能主张有四个独立创新。A02 有实质机制差别，但本轮没有正面结果。
