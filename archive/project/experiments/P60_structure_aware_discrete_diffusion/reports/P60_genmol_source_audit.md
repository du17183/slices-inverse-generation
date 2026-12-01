# 官方 GenMol 和 BioNeMo MoCo

【已直接核查】Lee 等，*GenMol: A Drug Discovery Generalist with Discrete Diffusion*，ICML 2025。官方仓库 `add09fc83b7255bd09c797e527c0f4b51f5fb7c1`。Apache-2.0 代码和单列的权重许可；作者提供 NGC v1/v2 checkpoint、训练入口 `scripts/train.py`、配置 `configs/base.yaml`、`utils_data.py:63` UserDataset。SAFE 是分子片段和附着标记的序列，与 SLICES 整数周期边没有词表或节点语义兼容性。权重未下载。

`src/genmol/model.py:34,110` 绑定 BioNeMo MoCo 0.0.2.1 的 MDLM、loglinear 噪声、离散 mask 先验和带权 NELBO，默认 global mean。锁定 wheel 的 `mdlm.py:134–213` 确认与 MDLM 的 SUBS/噪声权重比同类；实际推理不是这里的 DDPM step。`sampler.py:56` 按最大 mask 个数定步，在每一步用 `step_confidence` 对采样类别的 log 概率加随步数衰减的 Gumbel 噪声，从仍为 MASK 的位置选一处（平手可能多处）。已固定位置保持。可选两次 forward 的弱上下文 guidance，本轮不移植。

`sampler.py:188` 对 SAFE dot 边界内随机选一片段，等概率决定 5–15 枚 MASK，受最大序列长度裁剪；移除原 span 并插入可变长度 mask。较短序列的 `mask_modification` 走 addmask。多轮 lead 搜索在 `scripts/exps/lead/run.py`，优化和性质排序当另一层策略。作者生成允许 decode/过滤或回退。P60 复用完整片段选区思想，采用固定事件宽度、标准 MDLM DDPM 一个共同 checkpoint、无多轮奖励筛选，回退与新编辑分开。

【已直接核查】从锁定的 GenMol 与 MoCo 执行原始 `remask` 与 `step_confidence` CPU 张量函数，2/2 检查通过。未执行 SAFE 权重推理或分子性能复现。

[正式论文](https://proceedings.mlr.press/v267/lee25o.html) · [官方代码](https://github.com/NVIDIA-BioNeMo/genmol) · [NGC 权重许可](../official_repositories/genmol/LICENSE/license_weights.txt) · [MoCo 固定版本](https://pypi.org/project/bionemo-moco/0.0.2.1/) · [源码执行证据](../logs/genmol_source_tests.log)
