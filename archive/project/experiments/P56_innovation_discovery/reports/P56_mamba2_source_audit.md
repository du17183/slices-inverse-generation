# 固定上游源码与依赖

| 代码位置 | 实际核查 |
|---|---|
| Mamba2 modules/mamba2.py:154,183,278,345 | 输入投影后用因果深度卷积及 mamba_split_conv1d_scan_combined/mamba_chunk_scan_combined。step 只收单 Token，普通退路对 ngroups 有约束，独立持 conv_state、ssm_state。 |
| ops/triton/ssd_combined.py 与 selective_state_update.py | fused chunk/scan 和原位状态更新，封存实码。 |
| models/mixer_seq_simple.py:30,190,277 及 utils/generation.py | 可配置插 attention，缓存分层，代码含 LM forward、生成和损失接口。 |
| Mamba3 modules/mamba3.py:160,314,442 | 完整序列 SISO/MIMO 分别调核，step 缺 CuTe 函数显式拒绝。 |
| Jamba modeling_jamba.py:192,558,618,725,906,989,1105 | 混合缓存、快慢前向、不同层按配置选 Attention 或 Mamba，MoE 可分层。 |
| Hymba HybridMambaAttentionDynamicCache 和 HymbaBlock.cuda_kernels_forward | Q/K/V 与 SSM 并行，KV/卷积/SSM 可独立更新，归一化后平均。作者注明 generation 原入口 batch1 限制和训练可 batch。 |

Mamba Git 固定 e9594ce1c732d97440f0332fdc43170a2294dbfa，Jamba 代码固定 Transformers v4.57.1 对应 8cb5963cc22174954e7dca2c0a3320b7dc2f4edc，Hymba 仓库固定 df5b2a95b9905534eb162305a5414bc43e37e84b。Hymba Hub 网页查到模型实现和短历史 6abbf5e，直接 HTTPS EOF，完整 Hub revision 未锁。GitHub REST 先遇到 403，再用官方 Git refs 与固定 raw 文件完成取证。

当前 Mamba 主线 pyproject.toml 要 Python≥3.10、Triton≥3.5、TileLang 0.1.8 和 Quack。Mamba-1 的 selective_scan_cuda 是显式构建选项，setup.py 分支检查 CUDA 11.6+。具体版本 ABI 和 Hopper 内核须单独测试。Hymba 作者方案为 Torch 2.5、CUDA 12.1/12.4，Jamba 快路涉及 mamba-ssm 和 causal-conv1d，Transformer 代码含 PyTorch 慢路。compute-2 现有 torch 2.9.0+cu128 和 Triton 可用，mamba_ssm、causal_conv1d、tilelang 均缺。此轮没有安装或 GPU 运行。

Mamba 130M Hub 文件 517 MB，Mamba-2 130M 258 MB。Hymba 1.5B BF16 参数本体约 3 GB，Jamba 52B 约 104 GB。以上不含训练及缓存，原模型的实测峰值/GPU 环境复现未核查。候选只用小 mixer，与这些权重无运行依赖。 [源码与大小](../literature/source_manifest.json) · [依赖](../logs/dependencies.log) · [Hymba 历史](https://huggingface.co/nvidia/Hymba-1.5B-Base/commits/main)
