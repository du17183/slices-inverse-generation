# 关系预测与周期图文献

来源访问日为 2026 年 11 月 25 日（Asia/Shanghai）。查读论文的原生任务、作者仓 README 和有证据的代码/权重发布。未下载或执行任何权重。未确认表示查阅页不能确认，不能据此推断无公开资产。

|方法、作者与来源|原任务与与 P53 的技术关系|作者实现、权重和可复用部分|
|---|---|---|
|**SLICES**，Hang Xiao 等，Nature Communications 2023|把晶体写成原子和有向表示的周期电压边，图论重构与增强已有。P53 新审计只在因果前缀及定点补全标签。|官方有编码、重构及生成例程。编码器无所需权重。复用冻结 EconNN 构图和解析。 [论文](https://doi.org/10.1038/s41467-023-42870-7) · [仓库](https://github.com/xiaohang007/SLICES)|
|**MatterGPT**，Yan Chen、Xueru Wang、Xiaobin Deng、Yilun Liu、Xi Chen、Yunwei Zhang、Lei Wang、Hang Xiao，arXiv 2024|属性条件自回归 SLICES，原始 LM 预测下一个词。P53 的非顺序余边监督保留该头。|作者仓有训练脚本；作者模型卡有权重，不能以此认定与本地 183/415 兼容。复用冻结因果主头。 [论文](https://arxiv.org/abs/2408.07608) · [仓库](https://github.com/YuanNang/MatterGPT) · [权重元数据](https://huggingface.co/xiaohang07/MatterGPT)|
|**SLICES-PLUS**，Baoning Wang、Zhiyuan Xu、Zhiyu Han、Qiwen Nie、Xi Chen、Hang Xiao、Gang Yan，Materials & Design 2025|空间对称性作为晶体表征的一部分，用于分类和自回归生成。周期三元组之外的额外对称条件与 P53 的余边作为标签不同。|官方含 `invcryrep` 和 train.py。本轮未确认公开 checkpoint 的具体适配性。可以复用对称槽与增强验证思想。 [论文](https://doi.org/10.1016/j.matdes.2025.113856) · [仓库](https://github.com/wbnbb/SLICES-PLUS)|
|**Identification of and symmetry computation for crystal nets**，Olaf Delgado-Friedrichs、Michael O’Keeffe，Acta Cryst. A 2003；**CrystalNets.jl: Identification of Crystal Topologies**，Lionel Zoubritzky、François-Xavier Coudert，SciPost Chem. 2022|周期网精确同构、对称和典范化已有。P53 的整数证书要求给槽位身份，范围更窄。|CrystalNets.jl 有可核验 Julia 实现，并非训练模型。可用于独立周期拓扑校核。 [Systre 论文](https://onlinelibrary.wiley.com/doi/abs/10.1107/S0108767303012017) · [Julia 论文](https://scipost.org/10.21468/SciPostChem.1.2.005) · [仓库](https://github.com/coudertlab/CrystalNets.jl)|
|**GraphRNN**，Jiaxuan You、Rex Ying、Xiang Ren、William Hamilton、Jure Leskovec，ICML 2018|观测的部分普通图条件下，节点及边序列生成已有。缺任意周期图表与 SLICES 前缀辅助任务。|作者仓含训练。权重未确认。可复用逐节点扩边对照思想。 [论文](https://proceedings.mlr.press/v80/you18a.html) · [仓库](https://github.com/JiaxuanYou/graph-generation)|
|**GRAN**，Renjie Liao 等，NeurIPS 2019|前缀图条件下联合生成边块，混合 Bernoulli 建模边相关，汇聚多种排序。部分图条件和多个后续边联合预测均不是新机制。|作者仓有训练入口；权重未确认。可复用块分布、多序消融。 [论文](https://arxiv.org/abs/1910.00760) · [仓库](https://github.com/lrjconan/GRAN)|
|**MaskGAE**，Jintang Li 等，KDD 2023；**GraphMAE**，Zhenyu Hou 等，KDD 2022|MaskGAE 明确根据可见图恢复被遮边。GraphMAE 主要重建被遮节点特征。R2 二元边补全属于既有预任务，未来集合按自回归前缀切割是协议差异。|两者有公开训练入口。未确认可直接复用的晶体权重。可复用固定 mask 下链接预测负对照。 [MaskGAE 论文](https://arxiv.org/abs/2205.10053) · [MaskGAE 代码](https://github.com/EdisonLeeeee/MaskGAE) · [GraphMAE 论文](https://arxiv.org/abs/2205.10803) · [GraphMAE 代码](https://github.com/THUDM/GraphMAE)|
|**CrysGNN**，Kishalay Das、Bidisha Samanta、Pawan Goyal、Seung-Cheol Lee、Satadeep Bhattacharjee、Niloy Ganguly，AAAI 2023|最近的晶体结构辅助重建先例。用晶体原子嵌入重建晶体连接多重图与边权集合，后用于性质预测。边权是键距离；P53 输入是因果离散前缀，输出为有电压坐标的余边关系。|作者 repo 有预训练脚本与 `crysgnn_v1.pth` 的发布说明，未下载或跑权重。可复用多重关系解码的阴性对照。 [AAAI 正文](https://ojs.aaai.org/index.php/AAAI/article/view/25892) · [代码与权重说明](https://github.com/kdmsit/crysgnn/blob/main/README.md)|
|**Matformer**，Keqiang Yan、Yi Liu、Yuchao Lin、Shuiwang Ji，NeurIPS 2022|用已有完整晶体坐标做周期不变量的物性图预测。输入的周期性参考不能直接喂给因果生成前缀。|官方训练代码。权重未确认。可复用局部周期特征作为离线 oracle 设计参考。 [论文](https://arxiv.org/abs/2209.11807) · [仓库](https://github.com/YKQ98/Matformer)|
|**DETR**，Nicolas Carion 等，ECCV 2020|以相互作用的槽和双边匹配训练无序集合，Hungarian 已有。不处理周期图等价。|有训练、matcher 与 Model Zoo 视觉权重。可复用匹配器结构而非其权重。 [论文](https://arxiv.org/abs/2005.12872) · [代码与权重](https://github.com/facebookresearch/detr)|
|**Efficient Joint Prediction of Multiple Future Tokens**，Kwangjun Ahn、Alex Lamb、John Langford，arXiv 2025 技术报告|通过瓶颈和教师强制预测联合未来 token。序列联合预测已有，而未来 token 序列与周期余边多重集合不同。|已读论文及其代码指向区，未确认作者训练仓或权重。可复用瓶颈和等容量消融。 [论文](https://arxiv.org/html/2503.21801v1)|

审计覆盖普通图补全、预测多个未来边、无序集合损失、周期图规范化及晶体多重关系监督。现有检索和源码未确认一个完整覆盖「同一因果 SLICES 部分图 + 电压多重集合 + 基框与节点共变的辅助预测」的已发表算法，检索范围不足以排除其他先例。本轮只能主张受控领域适配与数据限制核查。
