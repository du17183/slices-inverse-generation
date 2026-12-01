# 相关算法与部署核查

官方论文、会议和作者项目页核查于 2026-11-25（Asia/Shanghai）。[逐篇来源记录](../literature/sources.tsv)给出了作者、状态、代码入口、训练链、部署证据、决策变量和两套历史机制的差异。论文实验与生产部署分开记；未能从官方页面闭合的代码或训练入口记为未核查。未下载源码或模型。

- **Anytime 与主动测量。** 性能剖面、动态停止、反馈驱动贪心以及预算下主动观测，在 P58 之前已有明确形式。作用于同一个结构库的去重回报可能随任一前缀的观测上升或下降，尚没有自适应次模性或独立臂证明。[Zilberstein 1996](https://onlinelibrary.wiley.com/doi/abs/10.1609/aimag.v17i3.1232) · [Hansen 与 Zilberstein](https://cdn.aaai.org/AAAI/1996/AAAI96-182.pdf) · [Golovin 与 Krause](https://arxiv.org/abs/1003.3967) · [预算 BO](https://arxiv.org/abs/2111.06537)
- **预算搜索与 Bandit。** 固定 rollout 的方向级分配、按问题难度在线分配采样和逐步早停均已有可比基线。只在日志中存在的动作上有直接结果。随机记录策略或受控共享前缀的多动作才为离线比较提供支持，不能用已生成文件推断不存在的第三枝。[DORA](https://arxiv.org/abs/2506.15707) · [Strategic Scaling](https://arxiv.org/abs/2506.12721) · [CASE](https://aclanthology.org/2026.findings-emnlp.1983/) · [Li 等的离线回放](https://arxiv.org/abs/1003.5956)
- **最接近的现有任务和系统。** Text2Cypher 已有生成配额与执行导向的选择性精修。BMA-GAI 已显式选择贵的验证动作。DPA 已做反馈驱动的异构候选来源预算。SGLang、DistServe、精确投机及 DCCD 分别覆盖缓存与约束系统、推理计费、草稿验收及约束采样，相关已有机制不能独立作为新贡献。[Text2Cypher](https://arxiv.org/abs/2609.02324) · [BMA-GAI](https://arxiv.org/abs/2609.34322) · [DPA](https://arxiv.org/abs/2611.12293) · [SGLang](https://arxiv.org/abs/2312.07104) · [DistServe](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin) · [精确投机](https://proceedings.mlr.press/v202/leviathan23a.html) · [DCCD](https://arxiv.org/abs/2603.03305)

检索覆盖 2024–2026 的 test-time compute、rollout/bandit、structured generation、verification、serving 及早停，并以 Anytime、最佳臂识别、适应性次模与成本感知 BO 原文补足定义。这是针对机制对照的检索，不能证明文献不存在同类晶体实现。
