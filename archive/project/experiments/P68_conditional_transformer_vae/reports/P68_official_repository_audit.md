# 官方实现审计

2026-11-26 浏览公开项目和作者链接。外部工作均处于 PAPER/SOURCE 或 PARTIAL。P68 自行实现的数学合同已在本地独立完成 CPU 数值验证和 GPU 运行。

| 作者来源 | 可获得资产与接口 | 在冻结 P68 环境的复现边界 |
| --- | --- | --- |
| 原始 CVAE | 作者主页指向 GitHub，公开代码树为 MATLAB | 完整图像资产/依赖本轮未核查，原图像实验 PARTIAL。[作者主页](https://sites.google.com/site/kihyuksml/) · [作者仓库](https://github.com/kihyuks/nips2015_cvae/tree/master/matlab) |
| Sentence VAE | 论文给出自回归 VAE 机制和对照 | 未核实作者发布可直接执行的完整 checkpoint/config，PARTIAL。[论文](https://aclanthology.org/K16-1002/) |
| Optimus | README 提供运行布局、数据准备、Docker 和训练命令。路径 `code/examples/big_ae/modules/vae.py`，目录还包含官方修改的 GPT-2/BERT | Wiki/SNLI 及 BERT/GPT-2 Tokenizer 与权重；未执行外部模型全量训练。P68 只实现共享原理，PARTIAL。[官方 README](https://github.com/ChunyuanLI/Optimus#model-training) |
| JT-VAE | 官方仓库注明 Python 2.7、旧 PyTorch、RDKit，原论文脚本在 `jtnn` 和 `molvae` | 分子数据与组装模型不可作为 MatterGPT 权重，PARTIAL。[官方 README](https://github.com/kamikaze0923/jtvae#requirements) |
| CDVAE | 公开安装、数据、训练、生成、评价和 CPU 环境说明 | 晶体 3D diffusion VAE，采用自己的训练集与配置。未执行跨体系指标复现，PARTIAL。[官方 README](https://github.com/txie-93/cdvae#crystal-diffusion-variational-autoencoder) |
| Con-CDVAE | README 声明提供 checkpoint、两步训练数据样例以及 MP/OQMD 数据入口 | checkpoint 的真实运行及训练语料未核查，PARTIAL。[官方 README](https://github.com/cyye001/Con-CDVAE#datasets) |
| 句法-语义 Transformer VAE | 作者仓库公开 | 解决文本图句法/语义，不提供 SLICES/C2 兼容资产，PARTIAL。[作者仓库](https://github.com/SnowYJ/sem_syn_separation) |

实际实现用本地 MatterGPT v4.0.2、P17 checkpoint 与 P30 C2 函数。上游源路径和二进制 SHA 在 `manifests/`，未安装外部依赖或迁移外部权重。
