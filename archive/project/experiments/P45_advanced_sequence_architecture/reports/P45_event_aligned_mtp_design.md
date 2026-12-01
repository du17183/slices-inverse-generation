# P45 EA1 事件对齐的辅助预测

P43 真序列的 EDGE 为 U、V、period 三词。在 U 前的已见前缀末 t，标准 MTP 的头 2 预测 V、头 3 预测 period。EA1 交换这两个标签，把 period 分配给 head 2。当 period 本在 t+2 时保留原归属。其它位置与 EOS 或不足跨度不交换。每位置所监督的词元多重集和数量、训练输入、MLE、参数、运算量均保持与 M3 相同。未来事件类型和具体长度只用于离线目标分配，不馈入 Hidden State、位置 queries 或推理。Head2 成为变偏移的混合角色预测，前缀无法识别边界时有歧义。

【已直接核查】CPU 验证目标集合不变，修改未来后缀时 h 和 H1/H2/H3 不变。可交换位数量见 [CPU 回执](../data/preflight.json)。M3 和 M4 起始 Block、主干、schedule 相同，试验才能将差异归因于事件标签路由。EA1 的不同不等于普通 MLE 加权，因为独立远期头仍在。它与一般跃距 MTP 有先例，独立贡献需要 C2 生成或明确学习效率收益。是否执行以 [预注册门](../config/contract.md) 和 [终裁](P45_decision.md) 为准。[事件规范](../../P43_structured_sequence_research/reports/P43_event_representation_audit.md)。

## 实际 EA1 对照

M4 与 M3 同权重起点、同数据、同 2,000 步及同每批有效监督词元。M4−M3 的真前缀 NLL 差 -0.0318 [-0.0385, -0.0249] nat/token，长序列差 -0.0433 [-0.0581, -0.0288]。C0 和 C2 合理唯一率分别变化 -3.3333 [-6.7204, 0.2796] 与 -2.0000 [-3.8501, -0.1834] pp。预写判定为 **STOP**。两种模型的未来头在部署均关闭。单 Seed 固定请求的差异不足以证明重训可复制。[EA 机器判定](../data/ea_results.json)。
