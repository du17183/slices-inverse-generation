# Dgrammar 前沿修复强对照

【已直接核查】Guan-Ming Chiu、Jeng-Yue Liu，AACL 2026 long 225，论文明确给官方仓库 guan404ming/dgrammar，提交 `9ce36db0633041d7e782ea1f37bb3b651667e3c4`。在 `dgrammar/generate.py:475–548`：解析已生成前缀定位第一个非法 Token，对当前带噪 logits 屏蔽失败候选，用同次分数修当前位置，重新消费解析器并继续验证后续已填槽。初始化/动态 reveal、异步掩码以及需新增 forward 的 bounded autocomplete 分支与局部修复分开。作者全系统与此处固定长、不改变 EOS 的对照并非同一算法配置。仓库未发现独立代码 LICENSE，P61-C 依据论文独立实现，不复制作者代码到本算法。

A4 先走 A1 的同随机和配置，缓存每个可写 Token 揭示前的 logits。结束后重放首故障，最多修 8 次，每次在当前合法槽及真实冻结 C2 交集中按缓存 logits 抽样。若仅 EOS 覆盖失败，可将一个可写、冗余的节点引用改为缺失节点。保持原长度，额外 forward 为零。此处明示为 Dgrammar 风格强对照。原作者任务离线计分日志独立归档，不以其数字充当 P61-C 结果。

[论文](https://aclanthology.org/2026.aacl-long.225/) · [作者公开实现](https://github.com/guan404ming/dgrammar) · [A4 代码](../src/joint61.py)

【已直接核查】使用作者附带的归档日志和计分程序重算（非作者模型重推理）。例如 LLaDA 中等任务 511 条，Dgrammar schema 通过率 84.7%，归档平均时间 5.24 秒，LAVE 分别 76.1%、30.56 秒。首次归档文件布局有误，保留了报错。此结果与晶体的 SLICES 合法率、设备速度不可直接比较。 [重算原始日志](../logs/dgrammar_author_tables_retry.log)
