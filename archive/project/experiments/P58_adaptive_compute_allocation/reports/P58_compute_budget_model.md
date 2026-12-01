# 计算预算与计账合同

用三个向量分量报告计算。GPU active budget 是在同设备 stream 上测量已执行的 prefill、decode 前向工作，再分开登记 cache copy 和同步，重叠区间取并集。物理 forward、活动 row-token、padding row-token、batch size、prefix/suffix 长度、缓存命中及分支数同时保留。持卡时间从任务首次 CUDA 上下文到释放，计入 GPU·h 的账本，单独于 active-time。P46/P39 归档提供生成阶段的批次同步墙钟和部分分项，无法追溯单候选 active charge，也无法把调度后新 batch 的成本从旧 batch 均摊出来。

CPU 核数与并发度必须固定。近似服务需求按进程 CPU seconds 相加，涵盖语法状态/掩码、CIF 重构、结构合理性检查、StructureMatcher、指纹以及代理评估。汇总队列处理墙钟记录开始、完成与 worker 数，端到端墙钟保留相互重叠的生产者—消费者区间。归档 worker CPU 可能包含多阶段，重构 stage wall 与之不叠加，Matcher 的账本在 worker 之外另列。任何一段未观察到时整个成本该栏为 NA。

设 $B_G$ 为 GPU 活跃秒数，$B_C$ 为 CPU 核秒数。以实测租用单价 $p_G,p_C$ 核算且计价口径对应时，联合成本为 $B_G+\gamma B_C$，其中 $\gamma=p_C/p_G$。若按持卡收费须另用 GPU 持卡时长；若按核包或预留实例收费应以对应可计费 CPU 时段折算。本轮缺实际边际单价，也缺同一时间轴的两阶段服务，故采用独立约束 $(B_G,B_C)$ 或实测端到端墙钟，$\gamma$ 和联合效用记 NA。未用任意权重相加历史秒数。

输出 $Y(B)$ 为截至预算点已完成并按冻结匹配规则去重的合理结构数，$\eta(B)=Y(B)/B$。GPU active、持卡、CPU 服务和端到端分钟不能互换。本轮仅提供历史 CPU worker 服务分母和 P39 条件后缀位置分母，真实 GPU-hour、完整 CPU pipeline-hour 及端到端分钟下的 P58 政策差为 NA。P46 各 cell 的历史原始比值如需参照，可从同 cell 的已存端点和分项计时复算，不能用于新的调度收益。 [阶段成本](P58_pipeline_cost_attribution.md) · [成本回执](../data/p46_cost_attribution.json)
