# P28 FUDGE 论文与源码

Yang 与 Klein，NAACL 2021。核查 2026-11-22。已获取作者 master 提交 32c60893d9e03502197e2b6856b32516a4742a04 的源码归档，未下载原任务权重或复跑 NLP 基准。[论文 §3](https://aclanthology.org/2021.naacl-main.276.pdf) · [固定提交](https://github.com/yangkevin2/naacl-2021-fudge-controlled-generation/tree/32c60893d9e03502197e2b6856b32516a4742a04)

| 核查项 | 原方法与本项目 |
| --- | --- |
| 未来事件与训练目标 | 二分类器估计完整未来序列满足事件的概率。以完整结果的事件标签传给可观察前缀，用 BCEWithLogitsLoss。任务有差别，例如 topic 对所有位置的前缀用因果 LSTM 批量计算，formality 依 GYAFC 标签。P28 对快照形成能训练单高斯分布。 |
| 数据划分 | 原代码 data.py 对 topic 按 shuffle 后的文件头切出互不重叠验证、测试再训练。formality 读任务源划分。P28 由晶体 Group ID 划分 1,478 拟合、369 校准、238 验证，每个结构的四前缀同组。 |
| token 概率更新 | predict_topic.py 66–95、predict_formality.py 165–187 枚举每步 LM top-k 扩展，按扩展前缀打分。把二分类输出转成 log(sigmoid)，加到原 logit 后再筛选或归一化。作者默认预筛 200。P28 的词表为 183，评分整个词表后由冻结 C2 决定允许集。 |
| 校准 | 原作者核心方法以 BCE 学概率，审计的 topic/formality 推理路径未发现 P28 这种显式后校准。P28 在分离组按已观察 token 数校准高斯尺度，报告覆盖、Brier 与 ECE。 |
| 复杂度 | 无缓存每候选重跑前缀，时序判别器约 O(m·t) 每步。P28 复用真实前缀 GRU hidden，只预算一步扩展，约 O(m) 次 GRU step。m=183，实测额外耗时随未终止样本数变化。 |

对前缀 s 和目标事件 I，Bayes 分解为  
P(v|s,I) = P(v|s) P(I|s,v) / P(I|s)。  
给定 s 后分母对所有 v 相同，归一化后与直接累加 log P(I|s,v) 一样。省去分母不能构成 F3 消融。F3 在本实验定义为未校准事件 **log-odds**，其更新和 Bayes 的 **log probability** 一般不同。α=1 为标准更新，α=0、0.5、2 为关闭或温度化对照。原数值支持和冻结 C2 mask 保留。高斯区间质量用两端 CDF 差，稳定对数域计算。EOS 扩展用当前前缀事件值，避免使用未经训练的终态 marker。前 8 个正文 token 未覆盖前缀支持，关闭引导。CPU 用离散真值 Bayes、分母消去等价、α0 回归及尾端稳定性测试。

若基模型已对相同目标 I 条件化，则真实 P(I|s,v,I)=1。同一个独立边际概率再次乘入会改变已有条件分布。残差方案需要校准 P(I|s,v,c) 与经过认证的条件采样分布，当前不采用。P28 选择 P27 无属性监督的 Stage 1 模型，保留原双流、词表和 checkpoint，使用训练时同一 bias-only 接口。直接形成能条件 P14 只作外部对照。

[原训练目标](../external/fudge/main.py#L120) · [原前缀划分](../external/fudge/data.py#L124) · [原 topic 推理](../external/fudge/predict_topic.py#L70) · [原 formality 推理](../external/fudge/predict_formality.py#L165) · [CPU/Pilot 适配](../src/fudge28.py)
