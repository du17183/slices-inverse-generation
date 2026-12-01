# SLICES、MatterGPT、SLICES-PLUS、MatGPT 源码审计

2026-11-22 从公开 Git 引用固定源码。YuanNang 仓库是 YanChen32/MatterGPT 的 fork，作者论文版本另用 SLICES v2.0.0 固定。四个 Git 工作树保持原样。各个提交的作者日期和检出信息保存在 [Git 记录](../logs/remote/)。

| 源码与用途 | 检出提交 | 版本与文献 |
| --- | --- | --- |
| SLICES v2.0.0，论文同日发布的 MatterGPT 实现 | `fe955afc2f5e782dcdff7ae47781ad3fd2a2b3ce` | [GitHub Release](https://github.com/xiaohang007/SLICES/releases/tag/v2.0.0) · [MatterGPT arXiv 2408.07608v1](https://arxiv.org/abs/2408.07608v1) |
| YuanNang/MatterGPT，独立核查的 fork | `be8eadeb0aad99aab587d87bdc53402f5ad7b68e` | [fork 的根与历史](https://github.com/YuanNang/MatterGPT) · [原作者仓库](https://github.com/YanChen32/MatterGPT) |
| SLICES-PLUS，空间对称性编码与生成参考 | `d4dfb743dc413e0d292b04e2ce1e8af4c314b470` | [独立代码](https://github.com/wbnbb/SLICES-PLUS) · [arXiv 2410.22828v1](https://arxiv.org/abs/2410.22828v1) |
| MatGPT，scaled-token 与拼接条件模型参考 | `a2eaee254bc829f0cc19edce5cbf27bbc3d35d5e` | [独立代码](https://github.com/devalab/matgpt) · [IIIT-H 藏硕士论文](https://www.iiit.ac.in/publications/thesis.php?start=300) |
| SLICES v4.0.2 工程对照源码快照 | `94ef8e079b69c37138159805e3c701b8df87a5d7` | [锁定发布](https://github.com/xiaohang007/SLICES/releases/tag/v4.0.2) · [项目源码 SHA256](../configs/v4_source.sha256) |

## 论文时代 MatterGPT（v2.0.0）

- `MatterGPT/eform/1_train_generate/model.py:37–82` 的 `CausalSelfAttention.forward` 用线性 Q/K/V、三角遮罩和注意力 dropout。该文件 `Block.forward:85–103` 为 pre-LN 注意力和 4× hidden GELU FFN，两次残差。
- `GPT.__init__:106–133` 设 token、type、可学习的绝对位置参数、单栈 `blocks`、LN 和独立的无偏置 LM head。 `forward:193–239` 把全部数值属性用同一个线性层投影成一个前缀 token，拼到 token 序列前，从输出 logits 移除该位置。无属性条件交叉注意力。原生交叉熵对移位后的全部 token 计算。
- `configure_optimizers:147–191` 是 AdamW，按 bias／归一化／embedding 划分 decay。 `trainer.py:94–162` 设置原生 AMP、梯度裁剪和基于 token 计数的 warmup/cosine。脚本默认参数与额外提供的发布配置不能互推。
- `dataset.py:21–56` 采用固定 token ID、以空格分词、`>` 起始、`<` 补齐和作训练终止标签。 `train.py:50–104` 的默认路径为仓库 MP-20 示例，注释提及 Alex 路线。程序把 train+test 用于构造词表和最大长度。 `GPT.sample:243–313` 是自回归温度和 top-k/top-p；`generate.py` 提供对应采样入口。 
- YuanNang fork 的 `MatterGPT/1_train_generate/model.py:109–129,190–237` 保留单栈和一个属性前缀。 `train.py:29,53–104` 支持按列组装多属性。 `generate.py:21–50,98–119,150–165` 从 state dict 推断形状，但完整词表、属性列顺序和版本仍需认证。
- 在 v2 原模型源码上完成一次 CPU 反向工程测试。公开 Alex 带隙文件构造 132 个 token，窗口 397。8 例、两层 64 隐维测试模型得到尺寸正确的 logits、有限梯度和一次更新，CE 4.8694 → 4.6999。此测试的网络尺寸用于接口核查。 [CPU 日志](../logs/legacy_source_smoke.log)
- 作者 Hugging Face 公开权重页面显示约 350 MB 与可见 SHA。先前审计的 wrapper 配置为 132 词、397 窗、12×768、单路径，不能加载到 v4 的双栈 183×415。服务器官方权重端点遇 TLS EOF。Zenodo 公布三个任务权重，文件读取 403，未获得可严格加载验键的作者 checkpoint。 [HF 权重](https://huggingface.co/xiaohang07/MatterGPT/blob/main/pytorch_model.pt) · [本机传输日志](../logs/remote/hf_weight.stderr) · [Zenodo 成员目录](https://zenodo.org/records/16879675/preview/MatterGPT_dataset.zip?include_deleted=0)

## SLICES 结构接口和 v4.0.2 原模型

- SLICES 是结构表示和解码器。v2 的 `slices/core.py:198,1692,1831` 分别是解析、几何重构和包装入口。末级使用 `core.py:33–34` 的 CHGNet。2023 表示论文的初始末级为 M3GNet，v2 发布更新为 CHGNet。 [SLICES 2023 论文](https://doi.org/10.1038/s41467-023-42870-7) · [v2 变更说明](https://github.com/xiaohang007/SLICES/releases/tag/v2.0.0)
- v4 `MatterGPT/1_train_generate/model.py:53–157,158–177` 为原生 causal self-attention 和 pre-LN+GELU FFN。 `MatterGPT.__init__:180–208` 定义共享 token、type、可学习位置，分别独立的属性／晶系 Block，融合线性层、独立无偏置 LM head。 `forward:268–329` 按两个条件前缀分别运行两支，移除前缀后逐 token 拼接并投影。CE 包含重复 PAD。分支融合是固定线性层。
- v4 `dataset.py:17–76` 管理排序词表、BOS/EOS/PAD、7 个晶系 one-hot。 `train.py` 读 CSV，`trainer.py:28–44,89–124,147–233` 实施原 AdamW、线性 warmup、验证集 ReduceLROnPlateau、原生 CUDA AMP、梯度裁剪和按验证 CE 提前停止。 `model.py:331–417` 采样主链，`generate.py:148–158` 输出读出。开发基线只用新目录内的封存 v4 源码与固定数据划分。
- v4 `src/slices/core.py:202,471,1770,1912` 为解析、图校验、重构和包装。 `relax_backends.py:6–12,309–340` 给出 OAM-S 弛豫和 OAM-L 终态计能。固定 v4 CPU 后端给开发结果用，论文时代旧码的计算结果另列。
- SLICES-PLUS 的 `invcryrep/invcryrep.py:648–745` 显式编码对称性。 `space-generation/model.py:35–103,105–135,192–235` 是单栈 GPT，`crystal_system_emb` 将晶系离散 ID 作为前缀。 `space-generation/dataset.py:19–54,train.py:113,generate.py:61` 分别配套编码、训练初始化与 checkpoint 加载。所引用初始化文件缺失，训练不能从现有文件直接完整启动。

## MatGPT 独立实现

- `mat/utils/dataset.py:49–102` 管理 tokenizer 与每个 token 的数值幅度。 `mat/utils/models.py:14–66` 的 `ModifiedTransformerDecoder` 使用独立 token、可学习位置和 LM head，数值 token embedding 乘属性值，FFN 4× hidden，PyTorch decoder pre-norm。原生 decoder layer 有 memory-attention 接口，当前 memory 是全零张量，属性入口是 token 数值缩放。CE 忽略 PAD。 `mat-multi/utils/models.py:14–65` 延续此接口。
- `mat-concat/utils/models.py:31–70` 还提供把数值属性投影到一个前缀 token 的独立对照。 `mat/utils/models.py:157–186` 是 AdamW 和 LambdaLR；`mat/train.py:1–88` 为 Hydra/Lightning 入口；`mat/sample_property.py:35–48,106–153` 配套 JSON 词表、checkpoint 和采样。 `mat/sli_to_cif.py:20–53` 调固定 SLICES 解码接口。
- `mat/config/form.yaml:9–23` 的公开配置有 12 层、768 隐维、12 头、batch16。原环境依赖 SLICES 2.0.4、Torch 2.2.1、TF 2.15 和 MEGNet/MatGL。独立的 Figshare 数据与权重清单可在源码 README 中定位，文件 API 403，权重字节及运行未验证。不能互换固定词表的两个项目。 [MatGPT Figshare](https://doi.org/10.6084/m9.figshare.34330655) · [源代码](https://github.com/devalab/matgpt/tree/a2eaee254bc829f0cc19edce5cbf27bbc3d35d5e) · [本机 Figshare 记录](../logs/remote/figshare.status)

MatGPT 的正式出版记录已按题名和作者在 Crossref 核对，发表于 *Digital Discovery*，DOI `10.1039/D6DD00311G`。初查候选 DOI `D5CC06374D` 对应抗菌肽论文，已排除。 [MatGPT 正式记录](https://doi.org/10.1039/D6DD00311G) · [注册元数据](../logs/remote/matgpt_crossref_title.json)

## 原论文 S1 与本轮设置的差异

| 设置 | 论文 §Implementations / Table S1 | 当前 v4.0.2 开发实验 |
| --- | --- | --- |
| Transformer | 单栈 12 层、12 头、hidden768、FFN3072 | 双栈各 8 层、8 头、hidden512、FFN2048 |
| 词表与窗口 | 132，公开架构和仓库 Alex 带隙文件对应 397 | 183，415，有空间群编码和晶系条件 |
| 训练 | 50 轮、batch60、初始 LR 1e-4、各 dropout 0.1，S1 为 AdamW | 20 轮上限、batch36、峰值 LR 3.3e-4、原 v4 early stop 和 scheduler |
| 采样 | 温度 1.2，top-p 0.9 | 温度 0.9、top-k 50、top-p 0.9，预先固定 100 个请求每 seed |
| 评价 | 规范化字符串唯一性、结构新颖性及 DFT MAPE | 合格重构结构级唯一性与新颖性、代理 MAE 与窗口命中 |

原论文正文用 Adam 统称，表 S1 与发布源码均具体到 AdamW。论文采样文字提到 Gumbel-Softmax，v2 可执行路径 `model.py:254–313` 则是温度、截断、softmax 后的 `torch.multinomial`，未找到显式 Gumbel 抽样。本轮数据分母和评估器不同，论文表 1 数字不应与开发结果直接求差。 [原论文 PDF，页 6、13–15](https://arxiv.org/pdf/2408.07608)

MatGPT 的 Hydra `--cfg job` 通过实际导入并导出 form 配置。已验证独立入口和配置文件读取，完整训练仍依赖 Figshare 数据。 [实际 CPU 探针](../logs/matgpt_form_config_probe.log)
