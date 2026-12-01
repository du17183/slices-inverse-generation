# 文献与固定源码审计

访问日期为 2026-11-27（Asia/Shanghai）。上游源码以固定提交只读保留。分子模型的原任务运行与晶体权重替代均未执行。

## SPMM

【已直接核查】 论文使用 SMILES 和 53 维分子属性向量。分别编码属性和序列后，交叉注意力支持按属性生成结构、按结构逐属性预测。属性缺失用掩码处理。论文总目标包含双向及模态内部对比、下一词、下一属性和结构属性匹配，部分目标由 EMA 教师软化。固定实现先编码并经投影得到对比嵌入，再以交叉注意力做续写和属性回归。属性回归损失是 MSE，源码返回时乘 5，匹配使用交叉熵。训练入口按源码四项求和。位置在 [模型定义](../related_work/spmm/SPMM_models.py.source:16)、[对比与配对](../related_work/spmm/SPMM_models.py.source:126)、[回归与聚合](../related_work/spmm/SPMM_models.py.source:253) 与 [训练入口](../related_work/spmm/SPMM_pretrain.py.source)。

【已直接核查】 提交 `046976484f31b3cbc862b8f2094e38df72fcfce7`，Apache 2.0。权重和训练语料经 README 外链发布，权重未下载或执行。环境定义包括 PyTorch 1.13.1、Lightning 2.0.3、Transformers 4.30.1、RDKit 2023.3.1 与固定 PySMILESutils。该仓库的分子 checkpoint 不兼容 SLICES token。 [论文全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC10940637/) · [官方固定提交](https://github.com/jinhojsk515/SPMM/tree/046976484f31b3cbc862b8f2094e38df72fcfce7)

## BiSP-GP

【已直接核查】 论文把连续属性序列化为有语义的 token，结构和属性均使用自回归目标。公开代码仍有独立的 text/property 编码路径及交叉解码，发布的预训练 objective 同时包含对比、模态自预测或恢复、跨模态结构生成及属性续写五项。训练与推理显式拆分属性、结构和可选 scaffold；结构转属性入口从结构编码和属性 BOS 开始。P76 可用其方向隔离原则。属性数值 token 和 scaffold 仅作后续待检验对照。见 [前向与目标](../related_work/bisp/pretrain_model.py.source:69)、[训练求和](../related_work/bisp/pretrain_model.py.source:286)、[反向入口](../related_work/bisp/generation_property.py.source:39)。

【已直接核查】 提交 `57c6162d42f93062391f0babeb47e2865b1f8ced`。公开 README 提供 Drive checkpoint 入口，论文提供 Zenodo 归档。Lightning、Torch、Transformers 为导入项。精确环境版本、代码独立许可证及权重 SHA 未核查，仓库根目录未看到许可证。未执行原模型。 [论文](https://www.nature.com/articles/s42004-026-02093-5) · [固定源码](https://github.com/xmubiocode/BiSP-GP/tree/57c6162d42f93062391f0babeb47e2865b1f8ced) · [作者归档入口](https://zenodo.org/records/20115955)

## ALIGNN 与本地适配

【已直接核查】 ALIGNN 在周期原子邻接图和以键为节点的线图传递信息。MP 专用 `e_form` 和 `gap pbe` 归档含独立配置及训练/验证/测试材料 ID。执行使用 Env-A 中已安装的 Torch/DGL/ALIGNN/JARVIS，不执行下载来的脚本。审计上游 HEAD `f2366daa3413d28a825b46e34d001b5549b05a40`。NIST 源码条款见 `LICENSE.rst`。评估配置、权重和实际覆盖见独立评价报告。 [原论文](https://www.nature.com/articles/s41524-021-00650-1) · [官方注册表](https://github.com/usnistgov/alignn/blob/f2366daa3413d28a825b46e34d001b5549b05a40/alignn/pretrained.py) · [许可](https://github.com/usnistgov/alignn/blob/f2366daa3413d28a825b46e34d001b5549b05a40/LICENSE.rst)

【由数据推断】 学习双向性、结构输入隔离和缺失掩码可迁移。用早期多模态预训练逐项对照会改变训练预算。P76 首要假设只涉及冻结架构的条件 MLE 与共享骨干回归，使额外监督和计算成本可逐项对照。
