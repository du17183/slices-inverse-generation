# 数学机制去重

【已直接核查】C2 在可见前缀上限制合法动作，K2 增加未来 token 监督，PRA 检索先前的声明状态作为词表/指针融合候选。现有失败路线和边界见 [停止登记](P106_stopped_research_registry.md)，候选和三个基线逐项对照见 [去重 CSV](P106_novelty_comparison.csv)。

- **C05 活跃行。** 当前是 415 次批级 KV 前向。Orca 已把调度从请求移到迭代，PagedAttention 已处理 KV 分页和共享。仅保留活跃行是服务优化的任务移植。P33 的核心是草稿+验收，P58 的核心是重新分配候选计算，和保持每请求分布的行管理不同。若要成为独立机制，需要提出相对成熟调度有实质增量的、受 P96 CPU 重构约束的服务目标。 [Orca](https://www.usenix.org/conference/osdi22/presentation/yu) · [PagedAttention](https://arxiv.org/abs/2309.06180)
- **C07 证书级联。** 相同输入与完整后端身份才可共用回执。E2 图同构不推出 E3 几何。P96 已保留未知、P10 有等价缓存、P58 有后端分配。证明新证书的安全覆盖和盲样净节省之后才能重新判断。P104 六个单元内非空同字节请求重复为零。
- **C11 分组信赖域。** 在独立固定前缀上逐类限制概率漂移，与单一温度不同，与 P64/PCF 的分布保留目标十分接近。必须用盲化证据验证分组信赖域能预测 P77 类型的库外退化，并对普通早停和等权 KL。权重平均和 SAM 只是对照。 [SWA](https://arxiv.org/abs/1803.05407) · [SAM](https://arxiv.org/abs/2010.01412)
- **C21 全路径条件。** 记 F(h,b)=P(合法终止∣前缀 h,剩余长度 b)。当 F>0 时，p(a∣h,合法终止)=p(a∣h)F(ha,b−1)/F(h,b)。C2 直接逐步重归一，两个均合法分支先验各一半、后缀可达率 0.1/0.9 时，条件后验是 0.1/0.9。ASAp 已提出全路径调节；数学不同于 C2，但无法作为新原理或物理收益。 [Grammar-Aligned Decoding](https://papers.nips.cc/paper_files/paper/2024/hash/2bdc2267c3d7d01523e2e17ac0a754f3-Abstract-Conference.html)
- **序列级风险与偏好。** E[R(y)∇logπ(y)] 不要求 P96 可微；但若将参数族记固定零，就在训练中强化后端偏好。真实条件监督无法由双代理一致重建。近邻是 P31/32/34。 [MRT](https://aclanthology.org/P16-1159/) · [DPO](https://arxiv.org/abs/2305.18290)
- **架构/层次/多目标。** P41/P43/P35、P57、P85–92 已覆盖计划、结构事件、记忆和组件。新的潜码必须验证拓扑可逆和真实端点可识别；SSM 必须在 415 与优化后 Transformer 比实际性能；多任务梯度前须证实独立属性上的真实冲突。只换名不通过。 [MEGABYTE](https://arxiv.org/abs/2305.07185) · [Mamba](https://arxiv.org/abs/2312.00752)
