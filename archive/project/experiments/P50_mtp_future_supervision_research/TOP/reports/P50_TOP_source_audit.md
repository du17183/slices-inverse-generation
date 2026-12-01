# TOP 作者源码与论文核查

论文正式版为 ICML 2026 PMLR 306，作者 Zuhri、Fuadi、Aji。arXiv v2 §4、附录 A 的实验通过独立无偏置投影将最终隐藏层映射到同一词表。Flame 作者 fork 的 `configs/top_transformer_{340M,1B,7B}.json` 设置 W=4096，340M 配置线性层初始化标准差为 0.006。Flash Linear Attention fork 的 `fla/models/transformer_top/modeling_transformer.py:128–137,288–296,388–425` 验证头、初始化、标签左移及等权相加。`flame/train.py:380–399` 在预训练读入 2× context 序列，前半作模型输入，尾部提供排序标签；SLICES 每条独立样本在首 EOS 截止，后续无跨晶体目标。

`fla/modules/seq_to_top.py:42–62` 对左移标签取 d<W，包括 d=0。论文 Algorithm 1 写成 0<d≤W，公开教学实现也采用不同的右边界。迁移遵循作者实际训练 kernel。目标核心在 `fla/modules/fused_linear_listnet_loss.py:43–76,122–171`，生产移植以 PyTorch 显式浮点 softmax 保留目标语义，屏蔽本任务独立序列填充。

公开仓库提交引用固定于 `TOP/source/*.ref`，落地仓库为 `b347f4850887ada141231c6d1dd8492e0f20e28f`。合成实验在 `Next-Token-Failures/models/base_model.py:165–176`，不训练 prompt 标签。原文 Table 5，14.2M TOP 在 G(5,5) 上报告 100% 测试准确率，标准 MTP-4 为 19.5%。该实验使用 300,000 训练样本、10,000 测试样本和 100 epochs；语言模型为 340M–7B，最高 104B 训练 token。P50 是约 51M 参数的既有条件 MatterGPT 单 seed 迁移，结果不可与原论文数值直接比较。

[正式论文](https://proceedings.mlr.press/v306/zuhri26a.html) · [论文正文](https://arxiv.org/html/2508.19228v2) · [作者落地源码](https://github.com/zaydzuhri/token-order-prediction) · [训练配置](https://github.com/zaydzuhri/flame/tree/5bcd6b6423606e07b92dd2644ecc24d908d2c7a4) · [模型实现](https://github.com/zaydzuhri/flash-linear-attention/tree/9ae8c4cb092268592eb2f7034875b9bbbe8e626a) · [星图合成代码](https://github.com/zaydzuhri/Next-Token-Failures/tree/b72f80dba0ecfca5cc01e2d138c114103b2577c7)
