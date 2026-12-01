# P57-B 架构及版本差异先行报告

核查顺序为 P56 H5、P57-A 实现、P57-A 封存的 P57-B 草案、本次附件。三方给出的核心寻址相同。MatterGPT 双流 Transformer 保持为共同骨干，SSM 为 512→128 的附加残差递推。附件将 A1 简写为“纯 SSM”。原草案明确将 A1 定义为同一骨干上无 Node Memory 的 SSM 残差，并将替换整个骨干的实验单独列出。本轮沿用已封存的同祖先定义，未引入不同初始化或额外整网架构。A0 和 W3 是兼容历史强基线，在共同新请求上评价。

| 项 | 定义 |
|---|---|
| 权重、条件、词表 | P17 Seed42 原检查点严格加载，P46 Seed42 K=2 初始化和训练规则。形成能与晶系走原双流，词表183、原 Embedding 和原 LM Head 全部复用。对历史文件只读。在内存中更新各训练臂的 P46 原可训练参数。 |
| SSM | h 为原融合输出，z=P h，State 更新 S←exp(ΔA)S＋ΔxBᵀ。4头、每头32维、状态16，无新增卷积或归一化。CUDA 推理用 P57-A 核，训练用同代数的可微官方 SSD 分块计算并在冒烟核对数值。 |
| 写入 | 只在消耗完整元素声明后写声明位置的 z，20 槽，已写有效。训练通过可微 gather 把梯度传到历史位置，符号地址和合法域不求梯度。 |
| A1 | 同一 SSM 残差，检索项固定为零，无在线节点表。公共参数初始逐位相同。 |
| A2 | 相同节点表写时机、缓存维度、融合层和参数。在同一读触发时机按当前 z 与已声明、早于当前位置的槽做无参数点积相似度 softmax（除以 √128）。不用 U 编号选择槽。 |
| A3 | P56/P57A 的硬寻址。读完合法 U 后使用 parser.u 获取其旧槽，提供下一位置 V 的残差。禁止读取真实 V、未来 Token、CIF。 |
| A4 | 同一 A3 权重，保留写入、SSM 与融合，将读取向量置零。与历史草案一致，独立训练臂不存在。 |
| 残差和 K=2 | 原式 h＋α up(core.base(z＋out([y,read(r)])))，一个零初始化可训练标量 α。P46 K=2 单额外 Block，复用原 token head，原始等权 loss reduction 和 ignore=-100 保持。 |
| 解码 | 冻结 C0/C2、P28 首 EOS 和 StructureMatcher。GA-SRM 仅观察已经消费的输入，合法采样仍由 P30 决定正反例。 |

[冻结架构](../../../P56_innovation_discovery/reports/P56_hybrid_architecture_candidates.md) · [P57-A 生产接口](../reports/P57A_architecture_implementation.md) · [原预注册草案](../reports/P57B_training_preregister.md)
