# P0 官方代码审查

**PASS。** SLICES 4.0.2，官方主干 94ef8e079b69c37138159805e3c701b8df87a5d7。协议的九个源码入口均存在。

| 核查 | 实现 |
|---|---|
| 双分支 | MatterGPT/1_train_generate/model.py:180–205,268–328。等深因果 Transformer 分别接收属性和晶系，通道拼接后线性融合、LayerNorm、词表 head。本次采用双属性 shell 的每分支 8 层、512 隐维、8 头。 |
| 属性和晶系 | dataset.py:30–76 与 model.py:281–299。形成能和带隙原数值经 Linear。7 类晶系 one-hot 经另一 Linear。两分支各有前置 condition 和 type embedding。 |
| Token | train.py:99–115，根据 train+val 和 BOS/PAD 构建排序词表。当前 SLICES-PLUS 序列含前置对称/Wyckoff 编码与周期位移三元组。序列对称 Token 与晶系条件分别输入。 |
| Loss | model.py:325–326 预测下一词符的交叉熵，PAD 无 ignore_index。trainer.py 使用 AdamW、AMP、验证 loss 调度和早停。 |
| 采样 | model.py:331–417。温度、Top-k、Top-p。无 KV cache，逐步重新计算前缀。可选 FlashAttention，缺包走 SDPA。generate.py:148–167 调用合法检查后丢弃无效样本，独立观测入口负责保存全量。 |
| 图解析 | MatterGPT/1_train_generate/slices.py 的 check_SLICES 与 src/slices/core.py:471–560。应分别量化解析、索引覆盖、图秩、重复边。 |
| 几何重建 | core.py:1770–1924，由 from_SLICES 解析交给 tobascco_net.Net，查周期基，GFN-FF 构造几何目标、周期标准嵌入及 SciPy L-BFGS-B 拟合晶胞和坐标。 |
| 精修 | relax_backends.py:45–56、core.py:1900–1924。auto 默认 CPU NequIP-OAM-S 松弛 + OAM-L 单点。末级异常会返回两级结构及 0，不能把回退 CIF 算成完整精修。 |
| 调度 | MatterGPT/2_decode/run.py 与 workflow/script.py:44–91，批量执行图判定、解码和晶格检查。 |

[官方固定源码](https://github.com/xiaohang007/SLICES/tree/94ef8e079b69c37138159805e3c701b8df87a5d7)。
