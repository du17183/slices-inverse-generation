# 算法新颖性与证伪

**STOP。工程 GO，保留 B2。静态基线工程门通过项为 B2, B3。** EOS 活跃行和迭代级补入属于既有机制。B3 确实利用 C2 端点阶段和闭合 slack，并与共同前缀长度分组的无 C2 消融分开。历史档案提供当前状态对剩余长度的描述性关系，关系受已存窗口及生存选择影响。[状态诊断](P107_c2_state_signal.csv)

主要对照 B3/B1 同卡墙钟比 0.616 / 0.917 / 0.917。B3/B2 为 1.053 / 1.058 / 1.060。同 32/20 resident、去 C2 的比值 0.999 / 0.995 / 0.907。B2/B3 的 attention key padding 分别为 10653352.0 和 6018176.0，调度 CPU 则分别为 0.116 和 1.301 秒。较少 padding 与较重调度同时出现，墙钟资料支持时间权衡，不能把差异精确因果分给某一子步骤。公平性按同一模型、相同请求、时钟、后端、ID/RNG 和终点。公开框架未安装，本轮 B2 基于公开 Orca 机制做本地等语义实现，分页生成引擎的直接对照未完成。

只有三次一致地超过所有相关对照、长类 P95 合格且合理唯一端到端收益过门，才能标为第二算法候选。S³ 和不确定长度调度都已用长度预测分配计算，FastServe 已有 Token 级抢占。B3 的可检验增量只在当前 C2 语法状态提供的闭合信息。 [Orca](https://www.usenix.org/conference/osdi22/presentation/yu) · [PagedAttention](https://arxiv.org/abs/2309.06180) · [S³](https://arxiv.org/abs/2306.06000) · [FastServe](https://arxiv.org/abs/2305.05920) · [不确定长度调度](https://proceedings.mlr.press/v306/zheng26ae.html)
