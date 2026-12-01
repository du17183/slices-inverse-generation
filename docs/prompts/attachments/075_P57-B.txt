# P57-B：GA-SRM 单 Seed 算法收益验证
# Grammar-Addressed SSM Residual Memory
# Single-Seed Algorithm Pilot

## 一、研究目标

项目：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

第二核心算法候选：

**GA-SRM：Grammar-Addressed SSM Residual Memory**

中文：语法寻址的 SSM 残差记忆。

本阶段正式从工程验证进入算法收益验证。

P57-A 已完成生产级工程验证：

- 关闭 GA-SRM 后，原 MatterGPT logits 逐位一致。
- H20 增量与完整前向最大误差为 7.63×10⁻⁶。
- C2 两层分支回滚逐位恢复。
- 混合长度批次通过请求隔离和后缀扰动检查。
- 已验证最长 404 Token 的历史节点读取。
- 单步延迟增加 10.5%–14.8%。
- 分支回滚 P95 为 6.19 ms。
- 每请求新增 18 KiB 张量缓存。

P57-A 判定：

GO，可以进入 P57-B 单 Seed Pilot。

但目前没有任何证据证明 GA-SRM 已经改善端点预测或晶体生成。

本阶段的核心问题：

**在相同 SSM Backbone、相同训练数据和相同训练预算下，GA-SRM 是否比普通残差记忆更准确地访问历史节点，并最终提高 SLICES 的合理唯一结构产出？**

本阶段只做单训练 Seed Pilot。

不启动三个训练 Seed 的正式实验。

只有通过预注册门槛，才允许进入 P58 三 Seed 独立验证。

---

# 二、历史结果和代码审计

首先读取：

`experiments/P56_innovation_discovery/`

`experiments/P57_grammar_addressed_ssm_memory/`

重点文件：

- P56 GA-SRM 架构定义。
- P56 Node Memory 数学定义。
- P56 SSM Residual Fusion 设计。
- P56 候选新颖性审计。
- P57A 完整架构实现。
- P57A Node Memory Protocol。
- P57A Cache Equivalence。
- P57A C2 Branch Rollback。
- P57A H20 Kernel Benchmark。
- P57A Latency Analysis。
- P57A Parameter Accounting。
- P57B Training Preregister。

同时读取：

`experiments/P46_mtp_k2_replication/`

`experiments/P48_mtp_auxiliary_task_optimization/`

`experiments/P30_constrained_curriculum/`

`experiments/P35_factorized_structured_head/`

重点复用：

- P46 三 Seed K=2 结果。
- P48 W3 最强固定权重结果。
- P30 C2 冻结解码。
- P28 首 EOS 读取修复。
- P35 Pointer Head 失败分析。

P14—P57A 历史文件全部只读。

不得覆盖历史 Checkpoint。

## 2.1 P57-A 的真实寻址协议

必须严格保留：

1. 节点声明完整提交后，写入 Node Memory。
2. 当前 Prefix 消费一个合法 U 端点后，Parser 得到已确定的 U Node ID。
3. 使用该 Node ID 从 Node Memory 读取历史节点表示。
4. 将历史节点表示作为残差信息提供给模型。
5. 模型继续预测第二端点 V。
6. 后续周期标签仍由原始 LM Head 预测。

即：

**已生成的 U 是合法寻址依据，历史节点表示用于辅助预测 V。**

禁止将真实目标 V 作为查询输入。

禁止使用未来 Token 或最终 CIF 构造当前 Memory。

不能改变 P57-A 已验证的缓存协议和节点写入时机。

## 2.2 本轮研究的创新性边界

GA-SRM 不能简单称为 Mamba-2 + Memory。

必须证明：

- SSM 负责一般序列状态建模。
- Node Memory 保存显式历史节点表示。
- Grammar Address 根据已经生成的 U 确定读取位置。
- Residual Fusion 将历史节点表示引入当前预测。
- 原始 LM Head 保持不变。

本轮的独立贡献假设是：

**通过 SLICES 语法事件驱动的节点记忆写入和寻址，弥补一般 SSM 状态对远距离结构引用的显式访问不足。**

如果实验只证明增加 Memory 有用，却不能证明 Grammar Address 有独立收益，不能将其作为独立算法贡献。

输出：

`reports/P57B_historical_audit.md`

`reports/P57B_architecture_freeze.md`

---

# 三、P57-B-A：冻结实验架构

开始训练前，必须核对 P56 和 P57A 的真实架构。

特别注意：

不得擅自将 GA-SRM 改造成完整 Mamba-2 替换 MatterGPT。

必须以 P56 已冻结的 SSM 主干和 P57A 实际生产实现为准。

必须回答：

1. SSM 是替换原 Transformer Backbone，还是作为残差序列模块？
2. 原始 MatterGPT 权重如何迁移？
3. Property Conditioning 如何保留？
4. Token Embedding 如何处理？
5. 原始 LM Head 如何共享？
6. K=2 MTP 如何接入？
7. Node Memory 是否参与反向传播？
8. Memory Write 使用哪个隐藏状态？
9. Grammar Address 使用哪个 Parser 字段？
10. Residual Fusion 使用哪个冻结公式？

如果 P56、P57A 和 P57B 草案之间存在结构冲突：

先输出差异报告，不允许自行选择一个更容易实现的版本。

## A1. 模型接口

必须保持：

- 原始 SLICES Tokenizer。
- 原始 Vocabulary。
- 原始 Property Conditioning。
- 原始 Next Token LM Head。
- 原始 K=2 MTP 目标。
- 原始 C2 解码。
- 原始 CIF 重构后端。

除 GA-SRM 相关模块外，不修改其他模块。

## A2. 标准 K=2 MTP

所有可训练实验臂使用完全相同的 K=2 训练目标。

沿用 P46 冻结实现：

\[
L=L_{\mathrm{next}}+\lambda_{\mathrm{K2}}L_{\mathrm{future}}
\]

具体：

- 辅助预测头。
- K=2 预测目标。
- Loss Reduction。
- 辅助 Loss 权重。
- Mask。
- EOS。
- Padding。

全部以 P46 源码和配置为准。

不得重新搜索 λ。

不得增加 K=3。

不得加入 TOP、MuToR、LightMTP 或其他辅助 Loss。

本轮只研究 GA-SRM 架构。

---

# 四、P57-B-B：五组实验对照

本阶段设置四个主要训练臂和一个推理消融。

## B1. 实验矩阵

| 编号 | 方法 | 作用 |
|---|---|---|
| A0 | Transformer + K2 | 原始 MatterGPT 强基线 |
| A1 | SSM + K2 | 纯 SSM 基线 |
| A2 | SSM + 普通残差记忆 + K2 | 排除单纯增加记忆的收益 |
| A3 | SSM + GA-SRM + K2 | 核心算法 |
| A4 | A3 Checkpoint，关闭 Grammar Retrieval | 推理阶段机制消融 |

另外保留 P48 W3 作为外部生成参考。

## B2. A0：Transformer + K2

优先复用 P46 的兼容 Checkpoint。

使用相同的正式生成请求评价。

只有历史模型与当前数据和解码协议不兼容时，才考虑重新训练。

不允许直接将 A0 的 Transformer 权重与新 SSM 权重进行不公平的初始化比较。

A0 主要作为整体性能参考。

## B3. A1：纯 SSM + K2

不使用 Node Memory。

不使用 Grammar Address。

保持原始 SSM Backbone。

保留标准 K=2 MTP。

用于测量纯 SSM 的结构化生成能力。

## B4. A2：普通残差记忆 + K2

使用与 A3 相同的：

- Node Memory 容量。
- 节点写入时机。
- Memory Representation。
- 可训练参数量。
- 残差融合维度。
- Batch 结构。
- 缓存容量。

但不使用 Grammar Address。

使用 P57B 预注册中冻结的普通内容寻址或通用 Memory Retrieval 机制。

不得通过不同 Memory 容量或额外参数制造不公平比较。

A2 是本轮最重要的参数匹配对照。

## B5. A3：GA-SRM + K2

完整使用 P56/P57A 冻结架构。

必须保留：

- 节点声明完成后的 Memory Write。
- U 端点消费后的 Grammar Address。
- 对应历史节点的 Memory Read。
- Residual Fusion。
- 原始 V Token LM Head。
- 原始周期标签预测路径。

不增加新的预测头。

不增加新的辅助 Loss。

不修改 K=2。

## B6. A4：关闭 Grammar Retrieval

A4 优先作为 A3 训练后推理消融。

在同一个 A3 Checkpoint 上：

- 保留相同 Backbone。
- 保留相同 Memory。
- 关闭 Grammar Retrieval。
- 将对应残差贡献置零或使用 P57A 冻结的 Identity Path。

不得将 A4 的权重单独训练成另一个随机初始化模型。

这样可以测量 A3 的生成结果是否真正依赖 Grammar Retrieval。

如果 P57B 预注册文件明确规定 A4 为独立训练臂，必须先比较其机制差异并报告，不得静默更改。

## B7. 主要比较关系

必须分别回答：

A3 vs A1：

增加 Node Memory 是否有收益？

A3 vs A2：

Grammar Address 是否有独立收益？

A3 vs A4：

生成时关闭寻址是否导致性能退化？

A3 vs A0：

完整 GA-SRM 是否优于原始 Transformer + K2？

A3 vs P48 W3：

是否优于当前强训练方法参考？

不能只与冻结模型比较。

---

# 五、P57-B-C：初始化和公平训练预算

这是正式训练前的硬门槛。

## C1. 初始化审计

A1、A2、A3 必须使用相同的 SSM Backbone 初始化。

如果有新增模块：

- A2/A3 使用参数匹配的初始化。
- 相同层数。
- 相同维度。
- 相同 Normalization。
- 相同初始化规则。

不同实验臂不能使用不同的基础权重。

A0 使用兼容的历史 Transformer Checkpoint，作为外部强基线。

如果 MatterGPT Transformer 无法直接迁移到 SSM：

不得假装它们使用了相同初始化。

必须明确区分：

- 相同 SSM Backbone 内部的机制比较。
- Transformer 与 SSM 的架构比较。

## C2. 初始化来源

优先读取 P56 已冻结的 SSM 初始化方案。

不得自行下载不兼容的 Mamba 权重替代。

不得把 Transformer 层权重随意映射到 Mamba-2。

如果没有经过核实的 SSM 初始化 Checkpoint：

必须评估当前监督数据和无标签语料是否足以支持训练。

不能在没有初始化可行性证据的情况下直接开始完整训练。

## C3. 单 Seed

本轮只使用：

Seed 42。

A1、A2、A3 使用相同的：

- 初始化 Seed。
- 数据划分。
- Batch 清单。
- 数据顺序。
- Optimizer。
- Learning Rate。
- Batch Size。
- Gradient Accumulation。
- Gradient Clipping。
- Precision。
- Token Exposure。

Seed 42 只作为开发 Pilot。

不能将本轮结果描述为跨训练 Seed 稳定收益。

## C4. 训练预算

沿用 P46 的原始 Token 曝光和训练配置。

必须同时报告：

1. Equal Original Token Exposure。
2. Equal Optimizer Updates。
3. Equal Active GPU Time。

主要比较优先保证相同原始 Token 曝光。

另外提供近似等活跃 GPU 时间的 Checkpoint 对照。

不能只匹配更新次数而忽略 SSM 和 Memory 的计算差异。

## C5. Checkpoint

统一保存：

- 0%。
- 25%。
- 50%。
- 75%。
- 100%。

最终 Checkpoint 只能根据预注册的验证规则选择。

不得根据 C0/C2 正式测试生成结果选择 Checkpoint。

输出：

`reports/P57B_initialization_audit.md`

`reports/P57B_training_budget.md`

`reports/P57B_training_configuration.md`

---

# 六、P57-B-D：长距离节点引用预测验证

这是本轮第一主要终点。

P56 已发现：

留出集21.19%的端点引用跨度超过128 Token。

GA-SRM 的核心目标是改善这类预测。

## D1. 引用距离定义

使用真实节点声明位置和后续 U/V 引用位置。

必须区分：

- Token Position。
- 节点声明位置。
- 完整边事件位置。
- 引用位置。

引用跨度按照 P56 已冻结的计算口径执行。

不得事后修改距离定义。

## D2. 分桶

优先使用：

- 0–32 Token。
- 33–64 Token。
- 65–128 Token。
- 129–256 Token。
- 256 Token 以上。

如果历史数据分布与这些分桶不一致，报告覆盖率，但不能为了结果调整分桶。

## D3. 指标

分别统计 U 和 V：

- Top-1 Accuracy。
- Top-5 Accuracy。
- NLL。
- MRR。
- 正确节点检索率。
- 无效节点检索率。
- Memory Read Success Rate。

尤其注意：

GA-SRM 的主要设计是在消费合法 U 后，读取 U 对应的历史节点表示，辅助预测 V。

因此：

**V 端点的长距离预测表现是最重要的机制指标。**

U 的表现也必须完整报告，不能只挑选改善明显的指标。

## D4. 结构事件

统计：

- U 完整命中率。
- V 完整命中率。
- 周期标签准确率。
- 完整边 Exact Match。
- 多边连续预测准确率。

如果 GA-SRM 只改善 Memory Read，但没有改善 V 预测，不算机制成功。

如果 V 准确率提高，但完整边没有提高，必须报告这种差异。

## D5. 主要比较

重点：

A3 vs A2。

其次：

A3 vs A1。

A3 vs A4。

输出：

`reports/P57B_long_range_reference_results.md`

`reports/P57B_endpoint_prediction_results.md`

`reports/P57B_structural_event_results.md`

---

# 七、P57-B-E：C0/C2 端到端生成验证

这是本轮最终算法收益的主要终点。

不能只用真实前缀上的 Teacher Forcing 结果证明生成收益。

## E1. 生成方法

正式比较：

- A0 Transformer + K2。
- A1 SSM + K2。
- A2 SSM + 普通残差记忆 + K2。
- A3 SSM + GA-SRM + K2。
- A4 A3 关闭 Grammar Retrieval。
- P48 W3 作为外部参考。

A4 使用同一个 A3 Checkpoint。

所有模型使用相同的生成请求。

## E2. 请求规模

每个训练方法：

C0：500条。

C2：500条。

A3 与 A2 是最重要的配对比较。

A3 与 A1 也是主要配对比较。

A4 使用 A3 相同 Checkpoint。

如果预算不足：

允许在正式结果查看前统一降低到300条。

不允许某个实验臂使用500条，另一个只使用100条。

所有失败请求保留在分母。

## E3. 统一请求

所有方法使用：

- 相同目标形成能。
- 相同晶系。
- 相同 Sampling Seed。
- 相同 Sampling 参数。
- 相同 Temperature。
- 相同 Top-k。
- 相同 Top-p。
- 相同 C0/C2。
- 相同 Tokenizer。
- 相同 Parser。
- 相同 CIF 重构后端。
- 相同 StructureMatcher。

使用唯一 Request ID。

生成清单必须在训练结果和生成结果揭盲前冻结。

## E4. C0

严格使用 P28 修复后的首 EOS 截断。

不能保留 EOS 后续写。

统计：

- Syntax Validity。
- Parser Success。
- CIF Reconstruction Success。
- Reasonable Structure Rate。
- Reasonable Unique Structures。
- Training-set-excluded Unique Structures。
- Geometry Diversity。
- Formation Energy Proxy MAE。

## E5. C2

严格使用 P30 冻结的约束解码实现。

不能修改：

- 合法集合。
- 动态端点引用。
- 闭合预算。
- 节点覆盖。
- EOS 合法性。

统计：

- 合理结构数。
- 合理唯一结构数。
- 训练集外合理唯一结构数。
- 训练集匹配数。
- 几何多样性。
- 形成能代理 MAE。
- 目标命中率。
- 完整流水线吞吐。

## E6. 结构新颖性

必须区分：

- 字符串不同。
- 规范化 SLICES 不同。
- CIF 不同。
- 结构匹配后不同。

新颖性以冻结 StructureMatcher 和训练结构库为准。

不能通过随机改变 SLICES 序列化顺序制造新颖性。

## E7. 形成能代理

使用冻结 P0 代理模型。

明确标记为代理评价。

报告：

- 有效预测样本数。
- 共同覆盖样本数。
- 全部合理结构的 MAE。
- 共同覆盖结构的配对 MAE。
- Target Hit Rate。
- 不同组成和晶系分层。

不能称为 DFT 结果。

输出：

`reports/P57B_generation_results.md`

`reports/P57B_diversity_novelty_analysis.md`

`reports/P57B_property_control_analysis.md`

---

# 八、P57-B-F：计算效率与资源消耗

GA-SRM 增加了 SSM 状态、Node Memory 和检索操作。

必须测量完整开销。

## F1. 训练成本

报告：

- 总训练时间。
- Active GPU Time。
- Forward Time。
- Backward Time。
- Optimizer Time。
- 峰值显存。
- 参数量。
- 训练 FLOPs 估计。
- 有效监督 Token/s。

A1、A2、A3 必须分别统计。

## F2. 推理成本

分别报告：

- Prefill。
- Single Token Decode。
- Memory Write。
- Memory Read。
- Residual Fusion。
- Cache Snapshot。
- Cache Restore。
- C2 分支回滚。

## F3. 完整流水线

统一 CPU Worker 数量和重构后端。

报告：

- GPU Token/s。
- CPU CIF 重构结构/秒。
- StructureMatcher 时间。
- 合理唯一结构/分钟。

不能将 CPU 重构变快当作 GA-SRM 的模型生成收益。

## F4. Memory 成本

统计：

- 每个节点的 Memory 大小。
- 每个请求的缓存。
- Batch Size 增长时的显存变化。
- 不同节点数量的延迟。
- Memory Read 的实际耗时。

输出：

`reports/P57B_training_efficiency.md`

`reports/P57B_inference_efficiency.md`

`reports/P57B_memory_scaling.md`

---

# 九、P57-B-G：预注册 GO/STOP 门槛

正式训练前必须生成：

`reports/P57B_preregistered_analysis.md`

保存 SHA256。

读取现有 P57B 预注册草案。

已有门槛必须保留。

不得根据中间结果修改。

如果历史草案没有覆盖以下门槛，必须在训练和生成结果揭盲前补充。

## G1. 机制门

A3 必须：

- 正确读取历史节点。
- 长距离 Memory Read 成功。
- 不发生未来信息泄漏。
- 不破坏原始 Token 路径。
- 不产生缓存污染。

## G2. 长距离端点门

A3 相对 A2：

- 129 Token 以上 V Top-1 有明确改善。
- 256 Token 以上不能出现明显退化。
- 全部 V Top-1 不能明显下降。
- 完整边 Exact Match 应有正向信号。

建议把长距离 V Top-1 +3 pp 作为实际意义门槛，具体统计区间和样本覆盖必须同时报告。

## G3. 生成门

A3 相对 A2：

- C2 合理唯一结构至少提高3个百分点。
- C0 不得下降超过2个百分点。
- 训练集外合理唯一结构不能明显下降。
- 几何多样性至少保留90%。

A3 相对 A1：

必须具有明确的记忆机制收益。

A3 相对 A4：

关闭 Grammar Retrieval 后应观察到可解释的性能差异。

## G4. 属性门

相对强基线：

形成能代理 MAE 的恶化不能超过0.05 eV/atom。

必须使用共同覆盖结构计算配对误差。

## G5. 成本门

相对 A1：

训练和推理开销必须具有合理性。

延迟开销优先控制在 P57-A 已验证的范围附近。

如果训练成本明显增加，必须证明生成收益值得。

## G6. 统计门

本轮只有一个训练 Seed。

500条请求提供的是固定 Checkpoint 下的请求级统计。

不能把它当作训练 Seed 级置信区间。

本轮通过只允许 P58 三 Seed 正式验证。

不能直接宣布第二个算法创新成立。

---

# 十、P57-B-H：新颖性和论文贡献审计

必须单独回答：

1. GA-SRM 是否仅仅是普通 Memory Network？
2. 是否与 Neural Turing Machine 重复？
3. 是否与 Memory-Augmented Transformer 重复？
4. 是否与 Grammar-aware Retrieval 重复？
5. 是否与 Mamba-2 的 State Cache 重复？
6. 是否与 Pointer Head 重复？
7. 是否与 Graph Bias 重复？
8. 语法事件驱动写入和读取是否有独立技术价值？
9. U 触发的历史节点寻址是否具有明确的 SLICES 适配机制？
10. 是否真正优于参数匹配的普通残差记忆？

必须区分：

- 原论文已有机制。
- P56 提出的架构。
- P57A 工程实现。
- P57B 实际证明的新增收益。

如果只证明将现有记忆网络迁移到 SLICES 有效，论文应准确定位为领域算法适配。

不能将已有外部记忆机制直接宣称为原创。

输出：

`reports/P57B_novelty_audit.md`

---

# 十一、P57-B-I：训练中止条件

出现以下情况必须停止：

1. A3 的 SSM Backbone 与 A1/A2 初始化不一致。
2. Memory 写入存在未来信息泄漏。
3. Node ID 映射错误。
4. 训练过程中 Memory 状态与 Parser 状态不一致。
5. 梯度出现 NaN 或持续异常。
6. K=2 主任务严重退化。
7. 长距离引用预测明显退化。
8. GPU 资源不足且影响其他任务。
9. 实际训练成本超过预注册预算。
10. Checkpoint 保存或恢复不一致。

不能为了得到一个完整结果继续运行错误实验。

所有失败日志和已有 Checkpoint 保留。

---

# 十二、P57-B-J：compute-2 GPU 资源配置

服务器：

`compute-2`

指定物理 GPU：

**GPU 0、GPU 5。**

允许与其他任务共享。

不得独占 GPU。

不得终止其他任务。

不得修改其他任务配置。

## J1. 启动前检查

```bash
nvidia-smi
nvidia-smi -L
nvidia-smi pmon -c 1
lscpu
free -h
df -h
```

记录：

- GPU 0 型号、显存和利用率。
- GPU 5 型号、显存和利用率。
- 当前进程。
- 实际剩余显存。
- CPU 内存。
- 磁盘空间。

## J2. 设备映射

同时使用物理 GPU 0 和5：

`CUDA_VISIBLE_DEVICES=0,5`

进程内：

- cuda:0 对应物理 GPU 0。
- cuda:1 对应物理 GPU 5。

必须验证实际映射。

不得误用其他物理 GPU。

## J3. 共享训练

1. 不申请独占模式。
2. 不终止其他任务。
3. 不默认占满显存。
4. 根据剩余显存确定 Batch Size。
5. 使用 Gradient Accumulation 保持有效 Batch。
6. 监控其他任务显存变化。
7. 资源争用明显时暂停新的训练启动。
8. 允许 A1/A2/A3 顺序训练。
9. 如果资源足够，可以将两个独立实验放在两张指定 GPU 上，但必须保证训练环境和时间记录可比。
10. 不允许 TOP、MuToR 等已停止方法重新进入训练。

## J4. 训练预算

优先沿用 P57B 预注册预算。

如果预注册没有明确总预算：

先进行短时 Benchmark，测量：

- 单步耗时。
- 峰值显存。
- 训练 FLOPs。
- 完整训练估计时间。

再冻结总预算。

建议单 Seed Pilot 总 GPU 预算上限：

**4 GPU·h。**

该预算包括：

- A1/A2/A3 训练。
- 必要的 GPU 验证。
- C0/C2 生成推理。
- 必要的诊断。

CPU CIF 重构单独统计。

如果预估超过4 GPU·h：

先提交预算和原因，不得擅自扩展。

不得通过抢占其他任务完成实验。

---

# 十三、P57-B-K：正式执行顺序

必须按顺序执行：

第一步：读取 P57B 原始预注册草案。

第二步：审计 P56/P57A 架构与实际代码。

第三步：冻结 A1/A2/A3 初始化。

第四步：冻结训练数据和 Batch Manifest。

第五步：冻结预注册统计和 GO/STOP 门槛。

第六步：运行训练冒烟，验证 K2、Memory Write、Retrieval 和反向传播。

第七步：训练 A1 纯 SSM + K2。

第八步：训练 A2 普通残差记忆 + K2。

第九步：训练 A3 GA-SRM + K2。

第十步：保存并校验所有 Checkpoint。

第十一步：统一验证端点预测能力。

第十二步：统一生成 C0/C2 请求。

第十三步：执行 A4 推理消融。

第十四步：CPU CIF 重构和 StructureMatcher。

第十五步：统计新颖性、几何多样性和属性代理。

第十六步：计算训练和推理成本。

第十七步：完成新颖性审计。

第十八步：最终 GO/STOP。

不得根据中间结果修改后续实验臂的配置。

不得只训练 A3，再用未经匹配的历史结果比较。

---

# 十四、P57-B-L：交付物

建立：

`experiments/P57_grammar_addressed_ssm_memory/`

在现有 P57A 目录下新增独立子目录：

`P57_grammar_addressed_ssm_memory/P57B/`

不要覆盖 P57A 原始文件。

生成：

1. `reports/P57B_historical_audit.md`
2. `reports/P57B_architecture_freeze.md`
3. `reports/P57B_initialization_audit.md`
4. `reports/P57B_training_budget.md`
5. `reports/P57B_training_configuration.md`
6. `reports/P57B_preregistered_analysis.md`
7. `reports/P57B_training_results.md`
8. `reports/P57B_long_range_reference_results.md`
9. `reports/P57B_endpoint_prediction_results.md`
10. `reports/P57B_structural_event_results.md`
11. `reports/P57B_generation_results.md`
12. `reports/P57B_diversity_novelty_analysis.md`
13. `reports/P57B_property_control_analysis.md`
14. `reports/P57B_training_efficiency.md`
15. `reports/P57B_inference_efficiency.md`
16. `reports/P57B_memory_scaling.md`
17. `reports/P57B_novelty_audit.md`
18. `reports/P57B_decision.md`
19. `reports/P57B_experiment_summary.csv`

保存：

- A1/A2/A3 初始化 SHA256。
- A1/A2/A3 训练 Checkpoint。
- A4 消融配置。
- K2 配置。
- 数据 Manifest。
- Batch Manifest。
- 训练日志。
- 验证曲线。
- 原始 Token IDs。
- C0/C2 请求清单。
- 生成 Token。
- CIF。
- StructureMatcher 结果。
- Node Memory 读取记录。
- 长距离引用分析。
- 训练资源记录。
- 推理延迟。
- 统计脚本。
- 所有输入输出 SHA256。

---

# 十五、最终必须回答的问题

1. GA-SRM 是否真正改善长距离节点引用？
2. 是否改善 V 端点预测？
3. 是否改善 128 Token 以上的引用？
4. 是否改善 256 Token 以上的引用？
5. 是否改善完整边 Exact Match？
6. 是否优于纯 SSM？
7. 是否优于普通残差记忆？
8. Grammar Address 是否提供独立增益？
9. A4 关闭检索后是否出现预期退化？
10. 是否保留 C0 的生成质量？
11. 是否提高 C2 合理唯一结构？
12. 是否增加训练集外合理唯一结构？
13. 是否保持几何多样性？
14. 形成能代理误差是否可接受？
15. 训练成本是否合理？
16. 推理延迟是否可接受？
17. 是否优于 P46 标准 K2？
18. 是否优于 P48 W3？
19. 是否具有独立于普通 Memory Network 的算法机制？
20. 是否值得进入 P58 三 Seed 正式实验？
21. 是否有资格成为硕士论文第二核心算法候选？

---

# 十六、严格执行纪律

1. P14—P57A 历史文件只读。
2. 不覆盖 P57A。
3. 不覆盖历史 Checkpoint。
4. 不修改 C0。
5. 不修改 C2。
6. 不修改 Tokenizer。
7. 不修改 P30 Parser。
8. 不修改 P46 K2 Loss。
9. 不修改 P48 W3。
10. 不训练 K=3。
11. 不训练 TOP。
12. 不训练 MuToR。
13. 不训练 LightMTP。
14. 不重新训练 D3。
15. 不使用未来 Token 构造 Node Memory。
16. 不使用目标 V 作为 Retrieval Query。
17. 不允许读取未声明节点。
18. 不允许不同请求共享 Memory。
19. 不允许 C2 回滚后保留未来节点。
20. 不改变 P56 的 GA-SRM 核心寻址机制。
21. 不将普通 Memory 收益称为 Grammar Address 收益。
22. 不将长距离端点准确率提高等同于生成收益。
23. 不将单 Seed 请求级区间当成跨 Seed 置信区间。
24. 不只报告 C2。
25. 不只报告最佳 Checkpoint。
26. 不删除失败请求。
27. 不使用测试集调参。
28. 不将代理预测称为 DFT。
29. 不将理论速度称为实测速度。
30. 不为了得到 GO 而修改预注册门槛。
31. 不超过资源预算。
32. 不终止 compute-2 上的其他任务。
33. 所有失败和异常完整归档。
34. 所有新增文件通过 SHA256 校验。

---

# 十七、最终研究定位

第一核心算法候选：

**SLICES 动态端点引用与闭合预算约束解码。**

第二核心算法候选：

**GA-SRM：语法寻址的 SSM 残差记忆。**

已有有效训练方法：

**标准 K=2 Parallel MTP。**

本轮必须明确证明：

- SSM 的一般序列建模能力。
- Node Memory 的历史节点保留能力。
- Grammar Address 的定向检索能力。
- Residual Fusion 对端点预测的贡献。
- 长距离节点引用的改善。
- C0/C2 端到端生成收益。

特别是：

**A3 必须优于 A2，才能证明语法寻址机制本身有独立价值。**

如果 A3 只优于纯 SSM，但不优于普通残差记忆，则不能将 Grammar Address 宣称为核心创新。

如果 A3 改善长距离端点预测，却没有改善 C0/C2 生成，只能报告机制层面的收益，不能进入论文核心创新。

如果 A3 同时改善长距离端点预测、结构生成质量和效率，才允许进入 P58 三 Seed 正式实验。

现在开始执行 P57-B。

首先读取 P57B 预注册草案并冻结实验配置，然后在 compute-2 物理 GPU 0、5 共享模式下完成单 Seed Pilot。