# Mamba 系列与混合架构

访问日 2026-11-25。论文与正式发表状态按作者论文及会议目录核查。公开文本模型权重只验目录，均不直接兼容 MatterGPT 的 183 词表、512 维和双条件骨干。

| 方案 | 原论文和结构 | 实际代码、缓存、权重 |
|---|---|---|
| Mamba-1 | COLM 2024，输入决定 Δ/B/C，因果卷积及选择性扫描 | Mamba.forward、step、allocate_inference_cache：维护 conv 和 SSM state。官方例程含推理与生成，原训练数据和规模复现未认证。[论文](https://arxiv.org/abs/2312.00752) · [源码](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/modules/mamba_simple.py) · [权重](https://huggingface.co/state-spaces/mamba-130m/tree/main) |
| Mamba-2 | ICML 2024，SSD 分块计算与单步递推共享状态参数 | 查了 fused/non-fused scan、一步更新、混合 LM 工厂的 attn_layer_idx。SSM 层持有递推和卷积缓存，Attention 层另持 KV。有模型代码、生成例程、自然语言权重。[会议论文](https://proceedings.mlr.press/v235/dao24a.html) · [固定源码](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/modules/mamba2.py) · [权重](https://huggingface.co/state-spaces/mamba2-130m/tree/main) |
| Hymba | ICLR 2025 正式论文，2024-11-20 首次公开，层内并行 Attention＋SSM、归一化后融合、meta token、KV 复用和滑窗 | 源码 HybridMambaAttentionDynamicCache 持有四组缓冲。HymbaBlock 的 CUDA mixer 分支调用卷积、scan 与 attention。公开 LMFlow 微调示例，原大型预训练流程未核查。[ICLR](https://proceedings.iclr.cc/paper_files/paper/2025/hash/f32def07618040e540e0a6182e290562-Abstract-Conference.html) · [作者仓库](https://github.com/NVlabs/hymba/tree/df5b2a95b9905534eb162305a5414bc43e37e84b) · [模型实现及权重](https://huggingface.co/nvidia/Hymba-1.5B-Base/blob/main/modeling_hymba.py) |
| Jamba | 原版于 2024-03-28 公开，扩展版正式发表于 ICLR 2025，层深交错 attention/选择性 SSM，并含 MoE | 任务给的 ai21labs/Jamba GitHub 入口 404。实际代码见 Hugging Face Transformers 和 AI21 Hub，快慢 Mamba 路径、混合缓存、训练 forward 和生成接口可读，原预训练工程未证实公开。[原版](https://arxiv.org/abs/2403.19887) · [ICLR 扩展版](https://proceedings.iclr.cc/paper_files/paper/2025/hash/a9ed43fa31dc8b4a7d7a673d713dcb5f-Abstract-Conference.html) · [固定代码](https://github.com/huggingface/transformers/blob/8cb5963cc22174954e7dca2c0a3320b7dc2f4edc/src/transformers/models/jamba/modeling_jamba.py) · [权重](https://huggingface.co/ai21labs/Jamba-v0.1/tree/main) |
| Mamba-3 | ICLR 2026 正式会议论文，arXiv 2603.15569，作者发布为 2026-03-17。指数梯形离散化、复数状态、SISO/MIMO | 官方 Mamba3.forward/step/cache 持角度、SSM、K/V 特征（递推状态），CuTe DSL 步进、TileLang MIMO 与 Triton SISO 分开。公开至少 SISO 893M 权重，作者规模训练未复现。[ICLR](https://proceedings.iclr.cc/paper_files/paper/2026/hash/8abd2043b71a074278d5f687947bff9c-Abstract-Conference.html) · [预印本](https://arxiv.org/abs/2603.15569) · [作者发布](https://www.together.ai/blog/mamba-3) · [固定源码](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/modules/mamba3.py) · [权重](https://huggingface.co/state-spaces/mamba3-siso-893m) |

固定交替和并行已有直接先例。图序列 SSM 也有 Graph-Mamba 与 Graph Mamba。可单独验证的问题是语法解释器对已观察节点的寻址和写入时机。 [Graph-Mamba](https://arxiv.org/abs/2402.00789) · [Graph Mamba](https://arxiv.org/abs/2402.08678) · [Zoology](https://arxiv.org/abs/2312.04927)

[逐文件来源及 SHA](../literature/source_manifest.json) · [代码合同](P56_mamba2_source_audit.md)
