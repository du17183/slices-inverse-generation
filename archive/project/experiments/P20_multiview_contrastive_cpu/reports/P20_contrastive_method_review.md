# 可迁移的分子多视图机制

公开论文、作者代码和可见权重入口核查日期为 2026-11-22。这里只借鉴训练目标和实验对照。

| 工作 | 机制与下游 | 开源及权重状态 | 对 P20 的含义 |
| --- | --- | --- | --- |
| SMICLR，JCIM 2022 | 同分子的图与 SMILES 为正对，GIN 与序列 LSTM 分别编码，投影后 L2 归一化。作者代码将两批表示合并，温度 NT-Xent 排除自身项，其余不同样本在分母。无监督和半监督入口分开 | 作者有 `unsupervised/main.py`、`SMICLR.py`、`evaluate_embedding.py`。未在检索到的作者树或 README 发现预训练权重发布 | 借鉴正例、投影和组级检索。P20 使用同一 SLICES 主干及经核对的周期图，省去跨模态编码器。 [论文 DOI](https://doi.org/10.1021/acs.jcim.2c00521) · [源代码](https://github.com/CIDAG/SMICLR/tree/main/unsupervised) |
| MolCLR，Nature Machine Intelligence 2022 | 图增强使用节点掩蔽、删除边或移除子图。两视图 GCN/GIN + projector，NT-Xent。迁移为分子性质预测 | `molclr.py`、`finetune.py` 和 `utils/nt_xent.py`。作者 README 列出公开 GCN、GIN 权重目录 | 掩蔽/删边可能改变周期成键。可复用温度损失、等预算评估设计及分组迁移方法。 [论文](https://arxiv.org/abs/2102.10056) · [训练和权重](https://github.com/yuyangw/MolCLR#pre-trained-models) |
| SimSon，Bioinformatics 2025 | 同一分子的 randomized SMILES 正对。序列编码器对比预训练后做性质任务。代码对两投影视图构建余弦矩阵，去自身并计算对比损失 | 枚举器、`trainer.py`、`losses.py` 和训练命令可见。README 提供 Google Drive 数据和模型入口。当前未验证外链权重字节与 SHA | 最接近 P20。它的任务是性质预测，晶体上要单独验证周期图和三维等价。官方 SLICES 随机枚举加 InfoNCE 已有直接分子先例，独立贡献须来自明确机制或同预算下额外生成收益。 [论文 §3.2–3.4](https://academic.oup.com/bioinformatics/article/41/5/btaf275/8127203) · [训练及权重说明](https://github.com/lee00206/SimSon#data-directory) · [损失](https://github.com/lee00206/SimSon/blob/main/losses.py) |
| MoleculeSTM，Nature Machine Intelligence 2023 | 分子结构与文字双编码器对齐，用跨模态检索、文本编辑检验 | 作者仓库含预训练与下游代码和模型获取说明。本轮未下载权重 | 匹配身份与检索对照有用，性质标签或文字输入同一常量才能排除捷径。 [论文](https://www.nature.com/articles/s42256-023-00759-6) · [代码](https://github.com/chao1224/MoleculeSTM) |
| MolCA，EMNLP 2023 | 图空间经 Q-Former 接入语言模型，包含图文对比与 AR 任务。与已有开放生成路径共用编码接口 | 作者提供训练代码和 checkpoint 入口 | 提供将表示目标与生成目标分开的消融参考。这里没有图 Transformer 或 Q-Former 插件。 [论文](https://arxiv.org/abs/2310.12798) · [代码](https://github.com/acharkq/MolCA) |
| MolLM，Bioinformatics 2024 | 对齐包含 2D 图与 3D 几何的分子编码和生物医学文字。检索、性质、编辑等分开评价 | 作者提供 `pretrain/train.sh`、数据与 Hugging Face 模型 ZIP | 结构-序列对齐要明确几何输入是否是真值。P20 在相同序列输入上比较，避免因增加模态而改变参数和预算。 [论文](https://doi.org/10.1093/bioinformatics/btae260) · [代码](https://github.com/gersteinlab/MolLM) |
| GraphGIM，BMC Biology 2025 | 以分子图和 3D 几何图像为视图，测试分子预测 | 作者提供 GitHub。未确认发布权重 | 可借鉴多视图证据分层，使用图像不适用于周期商图保真。 [论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC12219247/) · [代码](https://github.com/cyli029/GraphGIM) |
| MolEmb，arXiv 2026 | 用双向对比目标对齐分子表征与文字，重点核对检索上下文 | 论文可见。本次未认证代码或公开权重字节 | 支持单列检索与性质评估。其模态和条件设计与 P20 不同。 [预印本](https://arxiv.org/abs/2608.23646) |

几何与等变性相关基础是 GraphMVP 的 2D 图与 3D 构象对应，图分支无需重复采用纯键删除构造等价晶体。MolFormer 用单序列掩码语言建模，可作为无对比预训练的同串对照。对 MatterGPT 因果解码器的迁移限于序列池化后的训练支路。 [GraphMVP 论文与代码](https://arxiv.org/abs/2110.07728) · [GraphMVP 作者仓库](https://github.com/chao1224/GraphMVP) · [MolFormer 作者仓库](https://github.com/IBM/molformer)

开发语料的独立结构数比 MolCLR 与 SimSon 的公开分子预训练规模小几个数量级。分子枚举的检索和下游性质结果没有证明 SLICES 的三维恢复率或条件生成提升。
