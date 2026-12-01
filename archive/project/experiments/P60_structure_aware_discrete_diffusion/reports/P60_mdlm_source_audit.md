# 官方 MDLM

【已直接核查】Sahoo 等，*Simple and Effective Masked Diffusion Language Models*，NeurIPS 2024。作者仓库固定到 `22cd7e54c2f27c21971297ca6186c26896de8bb8`，Apache-2.0。仓库含训练、采样、DIT 训练配置和 OpenWebText/LM1B 数据入口，HF 公开语言权重与 SLICES 的 183 词不同。本轮保留官方源码，运行真函数数学对照，不加载作者通用语言权重。

| 环节 | 官方位置与语义 |
|---|---|
| Forward | `diffusion.py:575` 采 Bernoulli，把干净 Token 置为吸收 mask；`noise_schedule.py:126` loglinear 调度 |
| SUBS | `diffusion.py:261` mask 类零概率；已知 Token 采用 delta 分布 |
| Loss | `diffusion.py:800–921` 抗对称采 t、噪声条件与 T=0 连续时间 NELBO，最后按 attention mask 中的真实 Token 除 |
| Reverse | `diffusion.py:612` DDPM 后验；未恢复位置选择保持 mask 或从模型的 clean 分布抽样；已揭示位置拷贝 |
| Backbone | `models/dit.py` 双向序列去噪模型；默认配置可不传时间特征。P60 用独立小型 SDPA 双向实现 |
| Length / special tokens | `dataloader.py` 与 `configs/config.yaml` 独立打包和 attention mask。P60 固定 415 输出槽，包含 BOS 时 416；首 EOS/PAD 保持独立 |
| 条件 | 论文默认语言密度建模，不自带 SLICES 形成能条件；P60 用单个连续属性微调。晶系信息保存在冻结输入 header |

【已直接核查】用原函数在 CPU 对照 schedule/q_xt/SUBS/NELBO，等价到 PyTorch 数值容差；下游训练使用真矩阵前向和反向而非静态 probe。P60 在固定 inpainting 中把可写部分初始化为 MASK，且对写入范围禁 BOS/EOS/PAD。此端点约束与训练的标准吸收目标分别记录。

[作者论文](https://arxiv.org/abs/2406.07524) · [作者代码](https://github.com/kuleshov-group/mdlm) · [独立数学合约测试](../tests/test_contract.py)
