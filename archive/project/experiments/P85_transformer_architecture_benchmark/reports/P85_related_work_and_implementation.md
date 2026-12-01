# P85 论文机制、源码与迁移范围

核查日期 2026-11-28。MatterGPT 使用 SLICES v4.0.2 工作树提交 `94ef8e079b69c37138159805e3c701b8df87a5d7`。实际原模型文件 SHA 和训练输入见 [输入身份](../manifests/input_identity.json)。

| 架构 | 论文和源码核查 | 本轮适配 |
|---|---|---|
| ResFormer | 原论文 §3.2 两个静态标量混合本层和首层 V。Learnable-ResFormer 原始初始化 (0.5, 0.5)。ACL/arXiv 页面未找到可认证的官方实现链接。 | 两个独立条件流各自复用自己的首层 V。每层标量 (本层, 首层) 初始化 (1, 0)。Q/K、位置、标准主头照旧。采用论文公式的重新实现。 |
| Canon-B | 原论文 §4 对拼接 Q/K/V 用残差因果深度卷积，核 4。官方固定提交 `211b28f2e9d453114ca5a1cbbb2d5a632ac60fcf`，`huggingface/modeling_llama_canon.py` 的 `LlamaCanonSdpaAttention`。 | 两个流的每层各有分组数为 3d 的独立卷积。按官方默认关闭偏置，卷积核为零且可训练。首个带偏置试跑独立归档。前缀用三步投影缓存，零左边界含条件 Token。沿用 MatterGPT 学习位置编码，未引入 RoPE 或 QK Norm。 |
| DenseFormer | 原论文 §3 和作者 `denseformer/denseformer.py:28` 的 `DWAModules`。固定提交 `c99a623bdb5f6611bf0d37e964c67ecbf15c3c19`。官方 DWA 将初始状态、过去块输出和当前块输出存入历史并做未归一化线性融合。末系数 1，其他 0。 | 两个流分别使用 period=1、dilation=1 的全层版本。只在当前时间坐标跨深度聚合。增量生成每步重新形成当地深度历史，无历史 Token 的额外 DWA 缓存。 |
| Gated Attention | 原论文 §3、表 1/2 的 G1 elementwise 版本。作者 `modeling_qwen3.py:314` 和 `:361`。固定提交 `f4c2a5f6ffd6ec709e0c60072c95ed4f5ce5b5d2`。 | 独立线性投影等价于追加 Q 投影的新增行。SDPA 后、输出投影前做逐头逐维乘法。原作 sigmoid 范围 (0,1)，迁移使用 2 sigmoid 和全零初始化，范围 (0,2)，保留初始单位门控。没有沿用原论文配平 FFN 宽度或较高学习率策略。 |

四项比较属于以既有权重为起点的函数保持微调，外部论文的从头预训练效果只说明研究动机。按 P82 BF16 更新和 P83 FP32 生成对照以减少内核差异。训练右侧 Padding 由因果掩码隔离并在 loss 中忽略。代码支持当前从 BOS 连续消费的固定 batch 契约。

[ResFormer 论文](https://aclanthology.org/2025.acl-long.1375/) · [Canon 论文](https://arxiv.org/html/2512.17351v2#S4) · [Canon 源码](https://github.com/zhuzeyuan/PhysicsLM4/blob/211b28f2e9d453114ca5a1cbbb2d5a632ac60fcf/huggingface/modeling_llama_canon.py#L467) · [DenseFormer 论文](https://arxiv.org/html/2402.02622v2) · [DenseFormer 源码](https://github.com/epfml/DenseFormer/blob/c99a623bdb5f6611bf0d37e964c67ecbf15c3c19/denseformer/denseformer.py#L28) · [Gated Attention 论文](https://arxiv.org/html/2505.06708) · [Gated 源码](https://github.com/qiuzh20/gated_attention/blob/f4c2a5f6ffd6ec709e0c60072c95ed4f5ce5b5d2/modeling_qwen3.py#L361)。

## 历史去重

| 阶段 | 源机制 | P85 对照 |
|---|---|---|
| [P17](../../P17_cross_attention/reports/P17_decision.md) | 属性条件记忆进入 Cross-Attention 和门控。当前插层适配判 STOP。 | P85 的 G1 仅修改原有因果自注意力的 SDPA 输出，沿用旧条件投影。 |
| [P18](../../P18_graph_attention_cpu/reports/P18_decision.md) | 对周期图语义设计 Attention 分数偏置，CPU 未放行。 | P85 无图边标签和额外 Attention Score 偏置。 |
| [P20](../../P20_multiview_contrastive_cpu/reports/P20_decision.md) | 等价视图采样和对比目标，数据支持未过整体门。 | P85 固定单序列、同 MLE 主监督。 |
| [P21](../../P21_condition_curriculum/reports/P21_decision.md) | 连续属性编码及课程学习，细粒度可控性尚未建立。 | P85 四模块都未变更编码或课程。 |
| [P57-B](../../P57_grammar_addressed_ssm_memory/P57B/reports/P57B_decision.md) | 独立语法寻址 SSM 残差记忆，联合门失败。 | ResFormer 用首层 V 和当前注意矩阵。Canon 用固定局部投影通道，没有 SSM。 |
| [P68](../../P68_conditional_transformer_vae/reports/P68_final_decision.md) | 条件潜变量、KL、活跃维门失败。 | P85 解码器没有潜变量。 |
| [P76-X](../../P76X_bsp_exploratory_pilot/reports/P76X_final_decision.md)、[P77](../../P77_finetuning_capability_retention/reports/P77_final_decision.md)、[P78](../../P78_independent_early_stopping_validation/reports/P78_final_decision.md) | 双向结构属性监督、早期保持、PCF。BSP 的代理方向冲突，后续复验未放行。 | P85 模块只用 MLE，比照同一早停规则。标准 K2 独立成臂。 |
