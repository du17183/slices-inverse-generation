# PoolDPP 论文和固定源码

【已直接核查】2026-11-22 检查预印本 2611.25003v1 和作者仓库 `9eaf64c6aa0d1dbd148b189ac35386c40771e4ff`，下载该提交的源码归档和 DPO 官方源码 `f8b8c0f49dc92a430bae41585f9d467d3618fe2f`，均存于本实验目录。PoolDPP 论文目标是在字符串全集上对固定大小 K 的无序集合赋概率，密度正比于各字符串质量的乘积乘嵌入 Gram 行列式。通常的 L-ensemble 可允许可变大小，k-DPP 则用固定基数的全部主子式归一。高相似嵌入使体积变小，在同一潜在方向上的重复项没有额外行列式收益。[原论文](https://arxiv.org/html/2611.25003v1) · [DPP 教程](https://arxiv.org/abs/1207.6083)

## 真实上游路径

| 项目 | 已核实实现 |
| --- | --- |
| 生成池 | `src/lm_dpp/sample_vllm.py` 从指定 LM 和局部温度 proposal 抽候选，保留 proposal 与 T=1 两套完整字符串 logp。重复候选在选择时折算成同字符串计数 |
| 质量 | `estimation.py:107–120` 的首选目标按 $w_i=p_{LM}(y_i)^{1/T}/p_{proposal}(y_i)$，若合并重复项乘其出现次数。放入核的行缩放为 $\sqrt{w_i}$。同文件还有 $p_{LM}^{2\beta}$ 的质量参数化及对照 |
| 相似度 | 文字嵌入向量的 Gram，使用归一化与论文所述嵌入偏移/标定。核可写 $L=BB^T$，行 $B_i=e^{s_i}\phi_i$ |
| 固定 k | `sample_dpp` 调用 `StableKDPP`。分级 SVD、log 空间 elementary symmetric polynomials、投影抽样。库文档说明极端权重分级处理的数值边界 |
| Greedy MAP | 每步取 $2s_i+\log\|r_i\|^2$ 最大的行并做正交投影，近似 MAP。它与随机抽样是两个不同入口 |
| 规模 | 复现脚本主设定 FineWeb N=400/k=10，Ambrosia N=200/k=3，GSM8K N=100/k=10。论文另外报告池尺寸敏感性。仓库注释中的单次 `--n-samples` 可小于总池预算，取决于跨温度汇总 |
| 复杂度 | 通用密集 L 需 O(N²) 内存，普通谱分解 O(N³)。论文低秩对偶以 D 维嵌入构造矩阵 O(ND²)、分解 O(D³)、投影抽样 O(NDk)，内存 O(ND+D²)。贪心残差矩阵约 O(NDk)、内存 O(ND)。分级 SVD 是代码中的具体数值后端 |
| 运行示例 | README 有 FineWeb/GSM8K/Ambrosia 和 CPU 复用预生成池的选择命令，以及数学与稳定性测试；`STAGES=estimate J=16 bash scripts/run_gsm8k.sh` 可复用原项目已有池 |
| 权重和额外模型 | 固定源归档中没有专用训练权重。复现论文生成需公开基础 LM、文本编码器及相应数据；只给定数值 kernel 时无需 LM。P31 的 Q1 只使用已有 MatterGPT 原 Checkpoint 的 CPU teacher forcing |

【已直接核查】固定源码的 `StableKDPP` 与 P31 穷举公式在三项 PSD 非均匀权重 fixture 上相符。6,000 次上游抽样的频率验收通过。未运行原论文生成，也未安装依赖。实际仓库命令和权重规模详见源归档。[上游 README](../external/pool-dpp/README.md) · [概率公式与选择](../external/pool-dpp/src/lm_dpp/estimation.py#L107) · [上游稳定核](../external/pool-dpp/src/dpp/stable.py) · [CPU fixture](../data/official_sampler_fixture.json)

## 本地晶体适配

P31 的选取对象是经过完全相同首 EOS、原生重构、几何护栏与 StructureMatcher 去重的有限结构集。Q0 等权，Q1 的对角因子是同源 CP 正文+首 EOS 的每 token 平均 logp 经过稳定指数缩放。历史 C2 过滤及等价结构去重后的 proposal 概率未存，原论文重要性比率不可核查。P31 的命名范围是 **PoolDPP 思想下的固定结构池精确 k-DPP**。小池最多 15 项，本地直接穷举 $\binom{N}{k}$ 个子集的对数主子式再抽样，复杂度为 O($\binom{N}{k}k^3$) 与 O($\binom{N}{k}k^2+N^2$)。原论文全集近似界和运行时间均不直接迁移。几何核、相对质量权重和独立评价见后续报告。

[官方提交](https://github.com/rycolab/pool-dpp/tree/9eaf64c6aa0d1dbd148b189ac35386c40771e4ff) · [源归档校验](../external/source_archives.sha256) · [本地选择](../src/select31.py)
