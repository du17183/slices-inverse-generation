# P45 候选与来源矩阵

【已直接核查】访问 2026-11-24，共 18 条论文和项目对照。表内训练/权重状态为发布文档可见证据，发现链接不等于下载或训练复刻。公开页面未确认的资产保留缺口。

【主观估计】六项顺序为算法/开源/成本/独立性/可量化/答辩，分值上限 25/20/20/15/15/5。GPU 预测为单方向小测，不等于论文成本。实测不覆盖表内未运行方向。

| 排名 | 候选、作者、年份 | 所见代码/权重 | 原任务 | 迁移、可测机制 | GPU·h | 风险 | 分数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | [Better & Faster Large Language Models via Multi-token Prediction](https://proceedings.mlr.press/v235/gloeckle24a.html) · Fabian Gloeckle 等 · ICML 2024 | 公开模型卡和推理入口，文件/权重受访问约束，原全预训未核实 [代码](https://huggingface.co/facebook/multi-token-prediction) | 代码生成和合成 induction 测试 | 复用原主干与 head，接独立未来头，效应为 C0/C2 与等计算 NLL | 本次实测见预算 | 监督冲突、规模和续训差异 | 94 (24,18,19,13,15,5) |
| 2 | [L-MTP](https://arxiv.org/abs/2505.17505) · Xiaohao Liu 等 · NeurIPS 2025 | 训练与发布模型见作者仓库 [代码](https://github.com/Xiaohao-Liu/L-MTP) | 离散 leap 多步预测 | 保留原头与词表，EA1 是独立对齐对照 | 0.3–1.0 | 跃距机制本身不新，难排除头分工 | 88 (24,17,16,12,15,4) |
| 3 | [Mamba-2 / SSD](https://proceedings.mlr.press/v235/dao24a.html) · Tri Dao、Albert Gu · ICML 2024 | 官方 Mamba2 和模型入口，训练分布资产非本任务 [代码](https://github.com/state-spaces/mamba) | SSD 与分块扫描 | 同 GPU 短长离散及 Attention–SSM 混合 | 0.5–1.5 | 原 checkpoint 部分可用，kernel 门未过 | 85 (24,18,12,13,14,4) |
| 4 | [Mamba](https://arxiv.org/abs/2312.00752) · Albert Gu、Tri Dao · COLM 2024 | 模块、运行与模型链接；本机 fused 依赖缺 [代码](https://github.com/state-spaces/mamba) | 通用选择性 SSM | 替换块做消融、沿用输入与 head | 0.5–1.5 | 短序列不一定占优，端点跨距 | 83 (23,18,11,13,14,4) |
| 5 | [Optimus](https://aclanthology.org/2020.emnlp-main.378/) · Chunyuan Li 等 · EMNLP 2020 | 现有训练/测试接口、模型发布说明 [代码](https://github.com/ChunyuanLI/Optimus) | 预训练语言 VAE | 小 encoder、原 H1、零初始 z 注入 | 0.4–1.0 | 潜变量 collapse、参考配置久远 | 83 (23,16,14,12,14,4) |
| 6 | [Mamba-3](https://arxiv.org/abs/2603.15569) · Aakash Lahoti 等 · ICLR 2026 | 实现入口可查；当前 tilelang 等缺 [代码](https://github.com/state-spaces/mamba) | 序列状态空间推理 | 只作跨长度对照，保持原 decode | 0.6–2.0 | 新 kernel/训练复杂，状态读出影响引用 | 80 (24,16,9,14,13,4) |
| 7 | [DeepSeek-V3 / sequential MTP](https://arxiv.org/abs/2412.19437) · DeepSeek-AI 等 · arXiv 2024 技术报告 | 推理及 MTP 权重入口；完整预训未发布 [代码](https://github.com/deepseek-ai/DeepSeek-V3) | 通用 MoE LM | 可借顺序训练但需改变各步条件合同，优先不采用 | 0.5–1.5 | 真后续输入与 P45 并行合同不同 | 78 (22,16,13,10,13,4) |
| 8 | [Jamba](https://arxiv.org/abs/2403.19887) · Opher Lieber 等 · 2024 技术报告 | 模型发布与推理说明；全文预训未核实 [代码](https://huggingface.co/ai21labs/Jamba-v0.1) | Attention/SSM/MoE | 借交替块不引入 MoE 混杂 | 0.6–2.0 | 独立机制容易和 MoE 混淆 | 77 (23,16,10,11,13,4) |
| 9 | [Falcon-H1](https://arxiv.org/abs/2507.22448) · Jingwei Zuo 等 · 2025 技术报告 | 模型档和推理说明，完整训练未核实 [代码](https://github.com/tiiuae/Falcon-H1) | 并行 SSM 与 Attention | 只参考并行分配，小宽注意力对照 | 0.8–2.5 | 已有块语义不兼容，调参成本高 | 75 (23,16,9,11,13,3) |
| 10 | [Byte Latent Transformer](https://arxiv.org/abs/2412.09871) · Artidoro Pagnoni 等 · ACL 2025 | 训练入口和 1B/8B 发布，下载许可另查 [代码](https://github.com/facebookresearch/blt) | 字节 patch 全局局部 AR | 参考层次压缩与等预算，不能载入原文本块 | 0.5–1.8 | P43-A 相近，当前 event 层无支撑 | 75 (24,17,9,11,11,3) |
| 11 | [Medusa](https://arxiv.org/abs/2401.10774) · Tianle Cai 等 · ICML 2024 | 有 head 训练与发布权重 [代码](https://github.com/FasterDecoding/Medusa) | 多未来头和树验收 | 借附加头的轻量对照，权重不能跨词表 | 0.15–0.6 | P33 推理重叠且不能拿效率当质量 | 74 (20,17,16,6,12,3) |
| 12 | [Latent Thought Models](https://arxiv.org/abs/2502.01567) · Deqian Kong 等 · ICML 2025 | 公开代码；预训练权重未核实 [代码](https://github.com/mingluzhao/Latent-Thought-Language-Models) | 显式先验和推理时后验计算 | 只借条件先验/抗忽略诊断，弱匹配旧权重 | 0.7–2.5 | 额外推理优化掩盖生成效率 | 74 (23,14,9,13,12,3) |
| 13 | [Dynamic Chunking / H-Net](https://arxiv.org/abs/2507.07955) · Sukjun Hwang、Brandon Wang、Albert Gu · ICLR 2026 | 例程和公开模型入口，完整大训练未核实 [代码](https://github.com/goombalab/hnet) | 端到端动态分块 AR | 对照因果分块和 token 块，原 head 需适配 | 0.6–2.0 | P43-A 后续参考，事件收益未证 | 74 (24,16,9,11,11,3) |
| 14 | [xLSTM](https://arxiv.org/abs/2405.04517) · Maximilian Beck 等 · NeurIPS 2024 | 有模块、训练示例和权重说明 [代码](https://github.com/NX-AI/xlstm) | 指数门控及矩阵记忆 | 做 RNN 轻量代替训练，不加载文本权重 | 0.6–2.0 | 长域证据不能直接迁移 415 位置 | 73 (22,16,10,10,12,3) |
| 15 | [EAGLE-3](https://arxiv.org/abs/2503.01840) · Yuhui Li 等 · NeurIPS 2025 | 有训练步骤和预发布草稿模型 [代码](https://github.com/SafeAILab/EAGLE) | 草稿网络与验证式解码 | 复用预测理念，原 C2 许可集验收成本需单测 | 0.5–1.5 | P33 重叠；另加计算 | 71 (21,16,12,7,12,3) |
| 16 | [Visual Autoregressive Modeling](https://arxiv.org/abs/2404.02905) · Keyu Tian 等 · NeurIPS 2024 | 训练脚本及视觉权重入口 [代码](https://github.com/FoundationVision/VAR) | 离散视觉潜码 next-scale | 参考层次控制，不直接换词表 | 1.0–3.0 | P41/P43 计划重叠，图硬标签改动大 | 70 (22,17,8,10,10,3) |
| 17 | [Pre-training Curriculum for Multi-Token Prediction](https://aclanthology.org/2025.acl-long.1243/) · Ansar Aynetdinov、Alan Akbik · ACL 2025 | 论文已核实，训练/权重状态未知 | 分阶段多步与下一词训练 | 可复用现有网络，变损失时序，在等曝光验证 | 0.5–1.5 | 与 P24/P30 课程混杂，未独立放行 | 67 (19,10,15,8,12,3) |
| 18 | [Adaptive Multi-Token Prediction](https://arxiv.org/abs/2610.28619) · Emile Anand 等 · arXiv 2026 | 验证器动态窗口论文，官方实现未核实 | 推理动态调节接受窗口 | 可对照 P33，量化验收率和时钟 | 0.1–0.5 | 与 P33 重叠；非质量训练 | 64 (19,9,14,7,12,3) |

主方向为独立 MTP；L-MTP、课程和 EA1 是机制对照，不算多个创新点。备选一为同参数的 Attention–SSD 混合，先核对短序列高效核。备选二为低维条件潜变量，由先验采样的端点结果才有裁决意义。实际放行参见 [最终判定](P45_decision.md)。
