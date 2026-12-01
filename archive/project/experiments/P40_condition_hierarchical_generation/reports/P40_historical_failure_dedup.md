# P40 历史机制去重与适用边界

【已直接核查】每项结论保留原试验范围。以下两条优先设计不会重用已关闭的实现或重新挑选旧验证配置。

| 历史机制 | 冻结结果及可用证据 | P40/P41 边界 |
|---|---|---|
| P16 动态端点与闭合约束 | 条件范围内强结构效应，综合 INCONCLUSIVE；串行唯一/分钟比 0.764，C3 没释放吞吐门 | 保留 C0 和固定 C2。新模块按同解码、同模型暴露量配对，没有从 C0→C2 的差额归因。[P16](../../P16_constraint_validation/reports/P16_decision.md#L3-L20) |
| P17 Cross-Attention / Dynamic Gate | 当前层位、约 500 步规则下 STOP；相同 C2 后无相称增量 | 小型 AdaLN 只调制原模块的归一化输入，保留原逐 token 自注意力与单次前向；没有新条件记忆或门控支路。[P17](../../P17_cross_attention/reports/P17_decision.md#L5) |
| P18 周期图 Graph Bias | CPU 准入 STOP，未做正式 Graph Bias GPU 训练 | 计划为先验外层离散变量，不在 Attention score 上加入图偏置。[P18](../../P18_graph_attention_cpu/reports/P18_decision.md#L3) |
| P19 动态合法端点损失 | 冻结主干动态集合损失未超过普通端点加权 | 新候选使用普通 CE。事件 NLL 仅为指标，不更改合法概率损失。[P19](../../P19_legal_endpoint_loss/reports/P19_decision.md#L3) |
| P20 多视图对比 | 有可用等价对与探针提升，最终 STOP，受组成捷径限制 | 潜在条件研究先看配方/晶系/长度控制；不以元素标签当实例对比目标。[P20](../../P20_multiview_contrastive_cpu/reports/P20_decision.md#L3) |
| P21/P22 连续映射、RBF、难度分位 | P21 条件/难度离线可行；P22 RBF STOP，离线 EOS 难度排序通过，课程仅初步放行 | 不试另一套 RBF/固定区间字典；预测可见粗计划和 EOS 训练排序是不同任务。[P21](../../P21_condition_curriculum/reports/P21_decision.md#L3) · [P22](../../P22_rbf_eos_curriculum/reports/P22_decision.md#L3) |
| P27 无标签预训练＋条件迁移 | 含省标签信号，等预算与修正首 EOS 读出后未放行 | P40 用其标准化权重做机制复核，后续公平冻结控制复用既有权重。可归因重点是新模块。[P27](../../P27_pretrain_transfer/reports/P27_decision.md) · [P28 读出纠正](../../P28_fudge_mbr/reports/P28_decision.md#L5-L8) |
| P28 FUDGE / MBR | FUDGE 与结构 MBR 未扩大，属性 MBR 因代理门 BLOCKED | 不附加未来成功判别器，不筛选终点。先验由属性与晶系预测且独立采样一次。[P28](../../P28_fudge_mbr/reports/P28_decision.md#L3-L14) |
| P29 随机等价增强 / CFG | 随机增强仅替代序列泛化 CONDITIONAL GO，形成能 CFG STOP，生成均未放行 | 保持同一 token 化。新模块不做条件 dropout 或双条件外推。[P29](../../P29_serialization_cfg/reports/P29_decision.md#L3) |
| P30 C2 / EOS 课程 | P30-A 结构收益 54.67 pp，整体几何护栏失败；P30-B 课程 STOP | C2 效应和几何代价同时进入论文。层次计划是显式推理变量，训练数据顺序始终配对。[P30](../../P30_constrained_curriculum/reports/P30_decision.md#L3-L13) |
| P31 DPP / DPO | DPP STOP，DPO 标签数据门 BLOCKED | 不使用多候选集合或偏好对；不把 DPO 数据 BLOCKED 写成验证算法无效。[P31](../../P31_dpp_dpo/reports/P31_decision.md#L3) |
| P32 MRT / Graph-aware DBS | 当前损失与搜索设置 STOP | 不重用固定候选重构风险训练，无多束择优。[P32](../../P32_mrt_graph_dbs/reports/P32_decision.md#L3) |
| P33 Exact Speculative | 精确性 PASS，推理工程 CONDITIONAL GO，独立创新 STOP | BLT 分块备选不走草稿拒绝或缓存复用，把完整串分解成预测事件才有增量。[P33](../../P33_exact_speculative_decoding/reports/P33_decision.md#L3-L9) |
| P34 MAP-Elites / GRPO | 两个 STOP | 不使用周期图前缀变异或相同奖励，整体 NLL 与端点几何护栏先验固定。[P34](../../P34_mapelites_grpo/reports/P34_decision.md#L3) |
| P35 Pointer / 因子输出头 | 机制合同 PASS，三 seed 指针不及普通端点分类，整体 STOP | 保持 183 类 LM Head；计划只给粗状态，仍由原 head 生成每个 U/V。[P35](../../P35_factorized_structured_head/reports/P35_decision.md#L3) |
| P36/P37 静态、在线蒸馏 | 均在 seed 42 Pilot 后 STOP | 不把 C2 的教师分布移入训练目标。冻结 C2 只作为解码控制。[P36](../../P36_constrained_decoding_distillation/reports/P36_decision.md#L3) · [P37](../../P37_on_policy_distillation/reports/P37_decision.md#L3) |
| P38/P39 终止处双分支 | P38 归因支持有界测试，P39 整体几何门 FAIL 后 STOP | 每请求只在 BOS 前抽一次计划，单序列、无多分支回溯、无最优样本选择。[P38](../../P38_token_level_diversity_attribution/reports/P38_decision.md#L3) · [P39](../../P39_eos_boundary_branching/reports/P39_decision.md#L3-L18) |
