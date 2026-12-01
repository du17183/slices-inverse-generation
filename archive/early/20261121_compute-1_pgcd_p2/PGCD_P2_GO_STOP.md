# PGCD P2 决策

**C。已核查的作者资产未达到兼容门，采用统一配置的小规模 MatterGPT 重训路线。当前正式 GPU 实验 STOP。**

- 【已直接核查】公开 HF 的 132/397、单栈、无晶系接口与目标契约不相容。作者 Zenodo 有双目标候选，具体成员的词表、位置和 tensor 身份未核查。共有 129 项全部换 ID，增加 54 项、删除 3 项；没有直接迁移 checkpoint。 [权重来源](Weight_Recovery_Report.md) · [迁移合同](Tokenizer_Compatibility_Report.md) · [双属性接口](Dual_Target_Architecture_Audit.md)
- 【已直接核查】四臂共同 EOS 通过边界回放，原生 M1 拒绝的真实双分量保留。CIF 的较低秩距离图还表明原生 True 与精确秩 3 有可复现差异，未来务必分报。 [公平对照](M1_PGCD_Fair_Comparison_Protocol.md) · [回放及范围](Prefix_Safety_Expanded_Test.md)
- 【由数据推断】最小替代基线固定 183/415、双属性加晶系、1,903/238/238 划分和一个模型 SHA，训练成本估计单 H20 3–10 分钟。后续需先申请训练和小规模生成，固定下游验证资产与时间预算，才能决定五种子测试。现有证据尚不足以判断独立的有效晶体/GPU·h 或端到端效果。 [备用基线方案](Small_MatterGPT_Training_Feasibility.md)

本轮 GPU 3、4 均未使用。P0/P1 文件清单哈希复核通过。
