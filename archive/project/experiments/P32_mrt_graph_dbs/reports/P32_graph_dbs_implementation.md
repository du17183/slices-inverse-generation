# P32-B｜标准 DBS 与 Graph-aware 实现状态

【已直接核查】标准 Token DBS 在冻结 C2 合法后继上运行。每个束独立复制语法状态。同一步中，靠前组已经选择的 Token 产生 Hamming 罚分。EOS 立刻冻结，组内及最终池保留原始 log-prob 与惩罚后分数。CPU 固定 logits 测试覆盖 8 束、1/2/4 组、手算 Hamming 扩展、非法高分 EOS、有效终止、前缀缓存逐步等价、状态隔离及首 EOS 读出。 [代码](../src/dbs32.py) · [CPU 报告](../data/standard_dbs_cpu.json)

【已直接核查】图签名的主偏相关低于 CPU 放行线。P32 保留签名及独立 CPU 逐步轨迹。按协议停止 Graph-aware 分数接入和 B0—B5 实验。 [预测门](../data/graph_gate.json)
