# MatterGPT v4.0.2 的原生连续条件

【已直接核查】训练 CSV 中的 `formation_energy_per_atom` 和 `band_gap` 分别以 eV/atom 和 eV 读入。`train.py` 按属性列顺序取值，`SliceDataset.__getitem__` 原样构造 float tensor，训练与项目继续训练入口均无属性归一化、分箱或离散查表。冻结工程的单属性任务分别使用 NumProps=1，联合模型按形成能、带隙输入两个数值。

在 512 维隐藏空间，`prop_nn` 是单层 `nn.Linear(num_props,n_embd)`。第一支由 (Wc+b) 加属性类型向量形成一个前置向量，第二支由七晶系 one-hot 的线性映射加晶系类型向量形成一个独立前置向量。序列 token 有自己的 type embedding 与绝对位置。双原生因果栈输出沿特征轴拼接、线性融合、LayerNorm、原生无偏置 LM Head，随后从 logits 去掉条件位置。条件数值既不是词表里的 token ID，也不是 MatGPT 式缩放 token embedding。两个分支无新增 Cross-Attention 或动态 Gate。

推理把目标参数解析为 float 列表并沿用 `forward`。P14 任务级目标为形成能 −1.0、带隙 2.0。冻结词表 183、block 415。P21 六个单属性 M1 与三个双属性 M1 均按冻结架构 strict CPU 权重加载。固定真实序列后只改属性值，晶系仍取原记录。EOS 紧随正文，NLL 只包含正文及首 EOS，排除补齐。原模型训练的移位 CE 包含尾部补齐，二者口径明确区分。

| 项目 | 本地可核查入口 |
| --- | --- |
| 运行代码与属性顺序 | [官方 train.py](../../../repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/train.py#L66) · [冻结 P14 配置](../../../configs/development.json) |
| 编码、类型向量、条件融合 | [model.py 条件层](../../../repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/model.py#L180) · [forward](../../../repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/model.py#L268) |
| 训练输入与推理目标 | [dataset.py](../../../repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/dataset.py#L47) · [generate.py](../../../repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/generate.py#L125) |
| P21 数据、权重输入与 EOS 对齐 | [CPU 入口](../src/inference.py) · [P17 模型族定义](../../P17_cross_attention/configs/design.json) |

【已直接核查】历史生成后的带隙用固定 JARVIS HTS ALIGNN，形成能用 OAM‑L 的总能减去 chemPotMP 的元素参考并按原子数除。P14 同一 238 结构的代理 MAE 约 0.23235 eV 和 0.18608 eV/atom。P21 沿用标签做教师强制条件对照，本轮未调用代理评价器或生成材料。属性条件注入与生成评价独立。 [原代理源码](../../../scripts/property_proxy.py#L18) · [原代理误差与分母](../../../reports/baseline_report.md)
