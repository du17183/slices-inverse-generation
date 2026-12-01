# P40 候选总表与前五项设计
【主观估计】六项均为 0–5。按算法 25%、开源 20%、易实施 20%、可区分 15%、可量化 15%、答辩 5% 加权，满分 100。同分优先可测性、实施、ID。评分排序不覆盖数据门。作者图像/分子权重均未迁移。
| 排名 | ID | 候选 | 六项分 | 总分 | 依据 | 准入 |
|---:|---|---|---|---:|---|---|
| 1 | B04 | 可观测粗计划→局部 AR | 5/5/5/4/3/5 | 91 | 两个头的 heldout NLL 改善；组成之外的结构控制仍无证据 | P41 候选 B，仅 CPU 优先 |
| 2 | A02 | 属性流 AdaLN 零增量 | 5/5/5/3/2/4 | 84 | 只需小组件且可严格关停；真实结构控制门失败 | P41 候选 A，仅 CPU 准入草案 |
| 3 | A01 | FiLM 条件仿射 | 4/5/5/2/2/4 | 76 | 充分开源且改动小；P40 不支持单纯加强条件 | 只作 AdaLN 之后的机制消融 |
| 4 | B06 | 周期事件级可逆 Tokenization | 5/4/4/3/2/3 | 75 | 可做无损回环与闭合指标；轻量融合增量难隔离 | CPU 证伪备选 |
| 5 | B01 | 潜在计划 Transformer | 5/4/3/4/2/4 | 75 | 学习先验+后验可解释性待证，先试可观察计划 | 备选 |
| 6 | A07 | 条件 Token/KV Prefix-Tuning | 4/5/4/3/2/3 | 74 | 成熟可复用且改变注意力读条件的路径；未发现条件遗忘 | 备选，同 AdaLN 不并行 |
| 7 | B03 | 长序列层次 Transformer | 5/5/2/3/2/3 | 71 | 可参考 BLT，但窗口 415 的上下文瓶颈未建立 | 停 |
| 8 | B05 | 周期 Graph-to-Sequence | 5/5/2/3/2/3 | 71 | 训练期图易得，部署前的图分布与等价规范难 | 停 |
| 9 | B02 | VQ-VAE + Transformer | 5/5/2/3/1/2 | 67 | 需要训练码本/编码器/先验；保拓扑和低活跃码本难 | 停 |
| 10 | B07 | 两阶段分子 motif 迁移 | 5/5/2/3/1/2 | 67 | 代码成熟，现有分子 motif 未覆盖周期晶胞 | 只借分解 |
| 11 | B10 | Discrete latent diffusion | 5/5/1/3/1/2 | 63 | 开放代码全，但额外噪声过程、plan 定义与成本无依据 | 停 |
| 12 | A05 | 受控条件互信息正则 | 4/3/3/3/2/3 | 62 | 置换和构成对照可做；现阶段当诊断比作为优化目标可靠 | 仅控制诊断 |
| 13 | A10 | 计划条件 Flow Matching | 4/5/2/3/1/2 | 62 | 官方库健全，连续路径多次调用与四桶低维目标不相称 | 停 |
| 14 | B08 | Latent autoregressive prior | 4/4/2/3/2/2 | 61 | 先验和 posterior 两重误差，观测计划先判 | 停 |
| 15 | A09 | 多任务条件表示 | 4/4/3/2/1/2 | 59 | 带隙联合目标样本只有 18/6，需要外部数据 | 数据阻塞 |
| 16 | B09 | Hierarchical VAE | 5/4/1/3/1/2 | 59 | 多层稀疏数据，易全部将属性信号转交 decoder | 停 |
| 17 | A06 | 分层条件嵌入 | 3/3/4/2/2/3 | 58 | 轻，但只有一个属性，最易退化为另一数值编码 | 停 |
| 18 | A03 | Conditional VAE | 4/3/2/3/2/3 | 58 | 后验/先验均要学，存在坍缩和 oracle 与推理差 | 停 |
| 19 | A08 | 条件潜变量生成 | 4/3/2/3/2/3 | 58 | 必须验证从学到的条件 prior 采样，识别不足 | 停 |
| 20 | A04 | 可控解耦潜表示 | 4/3/2/2/1/2 | 51 | 统计独立假设与组成结构关系冲突，重复配方太少 | 停 |

## 前五项的最小设计

### 1. 可观测结构粗计划 → 局部自回归

HierG2G 的层次图解码与 VAR 的 coarse-to-fine 因式分解提供代码参考。MatterGPT 直接预测长串，早期决定的规模和边密度可能未显式传递至后续。新增 plan_labels.py、plan_prior.py、plan_adapter.py、train_plan.py；复用 183 类 tokenizer、冻结 MatterGPT/KV/C2、首 EOS 和重构。结构计数可逆性检查通过后，先拟合类别先验，再以普通 token CE 训练 0.1M 量级计划适配器，主干不重训。真 plan、晶系先验、等容量打乱 plan 都要测，部署端只允许预测计划。目标是长序列的自然闭合、合理唯一/分钟和结构几何护栏共同改善。先验失校准、对称或条件仅改变组成、大幅增加长串长度都可证伪。当前 P40 结构增量门失败，只做不触发 GPU 的设计。若另阶段重新达门，单 seed 估计 0.22–0.65 GPU·h。 [HierG2G 论文](https://proceedings.mlr.press/v119/jin20a.html) · [作者实现](https://github.com/wengong-jin/hgraph2graph) · [VAR 论文](https://arxiv.org/abs/2404.02905) · [作者实现](https://github.com/FoundationVision/VAR)

### 2. 属性流 AdaLN 零增量

DiT 的逐块条件 LN 是直接基线。MatterGPT 当前在输入前插一次，但节点事件偏好明显强于边与周期事件。新增 condition_adaln.py、train_adapter.py、cache_adapter.py；保留冻结主干、原注意力、原 CE 和 C2。计算条件依赖的仿射增量、比较无训练原权重、冻结同容量静态适配器、训练时置换能量条件。仅加载适配器，真线性等价、cache 对齐和梯度由 CPU 首检约束。若 P0 可靠子窗之外无法得到比静态器更强的组内能量方向，或只增加组成偏好，停止。期望在相同化学与长度范围改善非元素位置 NLL，并保留有效生成吞吐。未发现深层衰减，CPU 机制可验证，真实增益优先级低于直接规划。若重新通过数据门，单 seed 估计 0.16–0.50 GPU·h。 [DiT 论文](https://arxiv.org/abs/2212.09748) · [作者实现 models.py](https://github.com/facebookresearch/DiT/blob/main/models.py)

### 3. FiLM 条件仿射

CLEVR 中以条件调制视觉特征。只换中间激活的仿射位置，在同样三个属性层 FFN 残差支路加共享低秩 FiLM，不添加额外注意力。新增 condition_film.py；复用候选 A 的冻结训练、KV 及全部控制，使用普通 CE。控制完全同参的静态/同值 FiLM 和等参 AdaLN。对终点的预期和失败规则同 A，并检查条件是否只增大网络增益、导致 EOS 长度漂移。需要少量新参数训练，预计 0.16–0.50 GPU·h；与 AdaLN 共享目的，仅作替换消融，不作为独立并行创新。 [FiLM 论文](https://arxiv.org/abs/1709.07871) · [作者实现](https://github.com/ethanjperez/film)

### 4. 可逆周期事件级分块

参考 BLT 分离全局低频流和局部解码器。先以确定性的文法构造节点声明与 (u,v,Δ) 边事件，同原解析器逐事件回环。新增 event_codec.py、event_scheduler.py、event_adapter.py；第一版不换 183 类权重，冻结 AR 作局部拼写。若 CPU 合同通过，用 tiny event head 预测下一事件类别和相同事件内 tokens 的 CE，比较等参数局部头和长度配对边权对照。不能使用未来边作为分块条件，不允许额外候选、筛选或 pointer 替换。目标是端点与 EOS 正确性、合法唯一/分钟，在同生成 GPU/CPU 预算下统一计价。回环误差、速度下界不过或收益完全被 C2 吞没就停。只训小控制头约 0.24–0.75 GPU·h，真正替换完整层次模型成本未核查，且不推荐。 [BLT 论文](https://arxiv.org/abs/2412.09871) · [作者实现](https://github.com/facebookresearch/blt)

### 5. 潜在计划 Transformer

由 HierG2G 的层次潜表示与 CompVis 的压缩后生成思路得到。问题是可观测节点/边密度不能表达所有周期拓扑，也没有证据说明缺失信息可从原序列小样本可靠学到。新增 latent_encoder.py、latent_prior.py、latent_adapter.py；复用 C2、首 EOS、原 AR 和候选 B 的计划适配器与等化预算。先在训练期由编号不变图特征产生最多 8 类的 z，记录活跃类别、码本使用、同构重排一致性。分阶段训练监督/重构 CE 和 prior CE；oracle 后验仅作诊断。比较同参观测计划、按晶系置换 z、模型归一常量。无需重训主干，但编码器、先验和适配器需训练；若先过计划与结构增量门，单 seed 估计 0.35–0.90 GPU·h。期望补足同粗规模的闭合/边组差异。先验不校准、计划坍缩或预计终点收益低于可观测计划即停。 [HierG2G](https://proceedings.mlr.press/v119/jin20a.html) · [作者实现](https://github.com/wengong-jin/hgraph2graph) · [Taming Transformers](https://arxiv.org/abs/2012.09841) · [作者实现](https://github.com/CompVis/taming-transformers)

### 补充，第六名


原论文用虚拟前缀优化冻结语言主干。为属性流层使用小型 MLP 从真实形成能产生两个虚拟 K/V 槽，真实 Token 位置不变，基线关闭时完全不拼接，前缀只在缓存建好时生成。新增 condition_kv_prefix.py、cache_adapter.py，复用训练与解码。用相同首 EOS CE，配对静态、均值和可学习前缀，先验证新槽位的注意力不会用真实未来 Token。零值 K/V 仍可能改变 softmax 分母，需显式 bypass 实现关闭等价。候选对照同 GPU 请求数，KV 长度略增；估计 0.20–0.60 GPU·h。若只更动结构组成、自回归同条件对照不增加合理唯一/分钟或 cache 合同失败则停。 [Prefix-Tuning 论文](https://aclanthology.org/2021.acl-long.353/) · [作者实现](https://github.com/XiangLi1999/PrefixTuning)

