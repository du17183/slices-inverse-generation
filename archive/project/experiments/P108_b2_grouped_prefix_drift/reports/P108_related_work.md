# 相关工作与共同机制

【已直接核查】2026-11-30 查阅 32 篇作者原文或出版记录，按预测一致性、分组风险和校准、序列训练、图与结构预测、生成模型训练五类登记。每条记录附原始目标、方法、重叠/差异和可定位的文献标识。代码链接是参考来源，代码可运行性没有实测。会议、预印本年份分别记录。逐条见 [文献表](P108_literature_catalog.csv)。

1. **配对一致性。** R-Drop 对同例双 dropout 输出做对称 KL，UDA 对原样本与有标签保持假设的增广样本做预测一致性。SSDC 换为等价边序前缀与合法事件传输，其广义 JS 仍是既有一致性泛函。Mean Teacher、知识蒸馏及 R3F 提供固定或移动教师分布的普通对照。 [R-Drop](https://arxiv.org/abs/2106.14448) · [UDA](https://arxiv.org/abs/1904.12848) · [Mean Teacher](https://arxiv.org/abs/1703.01780) · [R3F](https://arxiv.org/abs/2008.03156)。
2. **分组信赖域和校准。** TRPO 用旧策略 KL 作约束，Group DRO 则最小化最坏组风险。P106/PDTR 可直接写为按结构组约束教师 KL，目标贴近这些先例；CGDR 缺可被观察的真实后继概率分布。温度缩放是必备校准对照，仅凭组均值预测不构成校准。 [TRPO](https://arxiv.org/abs/1502.05477) · [Group DRO](https://arxiv.org/abs/1911.08731) · [神经网络校准](https://arxiv.org/abs/1706.04599)。
3. **生成训练和推理。** Professor Forcing 匹配 teacher forcing 和自由轨迹，GKD 对学生实际前缀做蒸馏。两者提示训练分布与自由生成分开验收。PICARD 为增量语法裁剪直接先例。Grammar-Aligned Decoding 通过合法完成概率校正采样，显示局部支持相同仍不保证同一个完成分布。 [Professor Forcing](https://arxiv.org/abs/1610.09038) · [GKD](https://arxiv.org/abs/2306.13649) · [PICARD](https://arxiv.org/abs/2109.05093) · [Grammar-Aligned Decoding](https://arxiv.org/abs/2405.21047)。
4. **图与离散事件。** Janossy Pooling 将顺序敏感模型对置换求平均。Deep Sets 明确集合聚合不变量。GraphCL 用增广正/负例作对比。它们提供竞争形式，也暴露了错误正负例风险。普通图同构对周期边整数平移和未完成端点并无语义担保。 [Janossy Pooling](https://arxiv.org/abs/1811.01900) · [Deep Sets](https://arxiv.org/abs/1703.06114) · [GraphCL](https://arxiv.org/abs/2010.13902)。
5. **终点桥接。** MRT 和 DPO 通过任务级代价/偏好监督。Consistency Models 和 Flow Matching 有独立的轨迹对应或概率路径假设，无法给离散前缀的一致性提供终点标签。这批证据只用于检索先例和制定对照。 [MRT](https://arxiv.org/abs/1512.02433) · [DPO](https://arxiv.org/abs/2305.18290) · [Consistency Models](https://arxiv.org/abs/2303.01469) · [Flow Matching](https://arxiv.org/abs/2210.02747)。

【由数据推断】真正的差异需要由可验证的事件传输提供。举例，同一状态的两个下一事件如果只是不同拼写，语义可合并。若允许它们导向不同合法完成，保留其概率差异才能保护结构信息。当前证书只覆盖保守的边序与身份对齐，广义 JS 本身已有明确数学先例。

