# P100 算法机制与前作边界

- 经典 Pointer Networks 将输入位置作为输出类别。原 PRA 已经把局部声明位置读作数字端点概率。P100 继续使用这套映射。改的是键和查询特征。 [Pointer Networks，§2.3](https://arxiv.org/html/1506.03134)
- 动态实体语言模型已将上下文表示与实体身份、可更新记忆分开。NIAM 只把同一 SLICES 前缀中的声明隐藏态叠加元素和位置特征，各槽一条静态记忆。它没有跨晶体的身份嵌入，也没有引用后动态更新。 [Dynamic Entity Representations，§2](https://aclanthology.org/D17-1195.pdf)
- 已有图生成工作把节点选择设为图状态上的单独动作，RAT-SQL 已用结构关系调制读出。RCRQ 使用当前语法阶段和已见第一端点 U 的声明状态来调制下一端点查询。是否优于相同参数的隐藏态模型由本轮消融判定。 [Learning Deep Generative Models of Graphs，§2.3](https://arxiv.org/pdf/1803.03324) · [RAT-SQL，§2–3](https://aclanthology.org/2020.acl-main.677.pdf)
- NIAM/RCRQ 的特征路由和固定 C2 合法集针对 SLICES。本轮只评估冻结主干的教师前缀，不能用它确认生成结构或论文第二创新点。需要区分参数匹配优势、原 PRA 重新优化本身的收益，以及输出融合是否传递了改善。

文献核查日期 2026‑11‑29。 [历史 P98 方法对照](../../P98_pra_algorithmic_novelty_audit/reports/P98_mechanism_novelty_comparison.md)
