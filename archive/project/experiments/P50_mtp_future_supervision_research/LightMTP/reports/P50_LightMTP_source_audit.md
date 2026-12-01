# LightMTP 来源

arXiv:2610.06031v1 于 2026-10-05 提交。作者 Tamara Czinczoll、Julie Kallini、Gerard de Melo、Chen Shani。核对 arXiv 摘要、HTML、PDF 及第一作者项目页；检索标题、四位作者、LightMTP-C/S 与 GitHub/Hugging Face。项目页只给论文、引用与 arXiv 源。**Official training code not verified**，未核实官方权重。论文给足两种损失、目标层、停止梯度和训练设置，因此实施论文公式移植并记录未公开的接口细节。

论文主要为 nanochat 上约 1.4B–1.5B 参数的预训练，另有 12/18 深度复验。d24 默认中间层 16、k=4，主文本 Table 1 的 FineWeb-Edu byte-level PPL 为 NTP 1.683、LightMTP-C 1.683、LightMTP-S 1.684。该文本数据和训练目标不能代替 SLICES 生成测量。

[arXiv 版本](https://arxiv.org/abs/2610.06031v1) · [方法与附录](https://arxiv.org/html/2610.06031v1#S3) · [第一作者页面](https://taczin.github.io/publication/lightmtp/)
