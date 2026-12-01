# Attention 原始机制、源码与迁移

核查日期 2026-11-28。原论文作用范围和本轮最后两层的权重适配分开处理。

| 原论文 | 发表 | 算子 | 原文对照 | 本地取舍 | 出处 |
| --- | --- | --- | --- | --- | --- |
| Query-Key Normalization for Transformers | Findings of EMNLP 2020 | L2-normalize each q and k, then learn a softmax logit scale instead of using the fixed square-root scale. | Table 2 averages +0.928 BLEU over the strongest previous baseline on five low-resource translation pairs. | Add previously neutral interpolation at the final block on both branches. Estimate saturation, legal mass, and long references separately. | [论文](https://arxiv.org/abs/2010.04245) / [源码](https://raw.githubusercontent.com/CyndxAI/QKNorm/c628cb5d21f1475ba95db779a175748ff9efe940/QKNorm/layers.py) |
| Talking-Heads Attention | Preprint | Linearly mix dot products over the head axis before softmax, then mix attention weights over heads before multiplying V. | Table 1, 12 heads of size 64, held-out ln(PPL) 1.678→1.641 at 524,288 updates. SQuAD dev F1 90.87→91.38. | Late-head mixing is distinct from P86 layer mixing and P85 per-head output gating. | [论文](https://arxiv.org/abs/2003.02436) / [源码](https://raw.githubusercontent.com/tensorflow/mesh/e6798a2610a2c2f4c4cd236d8214422cb1ecc00a/mesh_tensorflow/transformer/transformer_layers.py) |
| Theory, Analysis, and Best Practices for Sigmoid Self-Attention | ICLR 2025 | Replace row softmax with elementwise sigmoid, with length-dependent negative bias to control the unnormalized sum. | Language/vision/speech ablations compare against tuned softmax. The paper reports a 17% inference-kernel speed advantage for FlashSigmoid over FlashAttention2 on H100. | Use an initially neutral single-block mix. Run native latency because P90 uses regular torch ops for the added path. | [论文](https://arxiv.org/abs/2409.04431) / [源码](https://raw.githubusercontent.com/apple/ml-sigmoid-attention/76a8d3ad9ac8c074de92cbe3791768924e7ebd86/README.md) |

QKNormLate 对两流最后两层使用每头温度 τ=e^θ 并混合逐头 L2 归一化 Q、K，仍使用因果 softmax。混合系数初值 0。P90 全层版本复用旧结果。源代码和归一化位置见 P90 固定源码表。

Talking-Heads 原版先用 Wpre 混合 attention logits，softmax 后再用 Wpost 混合权重，最后汇聚 V。TalkPostLate 固定前一部分为恒等，不执行独立前混合算子。权重 Wpost 初始为单位阵，检验后侧混合的独立增量。原 P90 双侧版本已完成。第三 Attention 留空，P90 已执行 Sigmoid、CoPE、FIRE，P86 已执行 Differential、SATFormer、AttnRes。

[本地架构](../src/models91.py) · [P90 文献、官方提交及代码正文](../../P90_beyond_mtp_transformer_component_search/reports/P90_literature_catalog.md)。
