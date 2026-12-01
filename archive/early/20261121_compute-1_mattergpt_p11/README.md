# MatterGPT P11 独立性质验证准备

**CONDITIONAL GO，历史验证基准可用。DFT 因软件与赝势未就绪而 BLOCKED。**

| 交付 | 结果 |
|---|---|
| 请求与候选 | 5,200 请求，3,832 个完整终态，2,425 份不同 CIF，严格去重 **2,410 个结构簇** |
| 已知与未证实 | 25 个训练重合，另 130 个见于公开参考，13 个只有近似关系，2,242 个覆盖不足 |
| 计算与标签 | 2,502 份历史重建收据。3,832 个 MLIP 形成能、373 个 ALIGNN 带隙。独立候选 DFT 和实验标签为 0 |
| 抽样 | 354 个 Legacy 独立结构。A/B/C 的 20/40/60/100 件备选均已划定，入选概率已保存 |
| 资源 | 当前可认证 DFT 容量 0。已准备 4 件独立工程试跑清单。A20 预算估计 2,932–14,496 core·h（含元素参考、未含凸包） |
| 结论边界 | 不能估 MLIP 对 DFT 的误差、真实双性质命中、E-hull 通过率或按资源计的真实合格产出 |

已完成的运行均为 CPU 数据读取、匹配与统计。零 DFT、GPU、真实采样、训练、重建或新增势评价。所有历史档案保持。 [16 项结论](reports/P11_GO_STOP_Decision.md)

## 文件

- 审计 [主账本](audit/Candidate_Master_Table.csv) · [历史计算](audit/Historical_Calculation_Records.csv) · [属性来源](audit/Property_Provenance_Audit.md) · [缺失标签](audit/Missing_Label_Report.md)
- 结构 [去重与分类](structures/Candidate_Group_Statistics.md) · [逐 CIF](structures/Structure_Deduplication.csv) · [新颖性](structures/Novelty_Classification.csv)
- DFT [环境](dft_protocol/DFT_Environment_Audit.md) · [协议](dft_protocol/DFT_Protocol.md) · [技术试跑](dft_protocol/Technical_Pilot_Manifest.csv) · [预算](dft_protocol/DFT_Budget_Estimation.md)
- 抽样 [规则](sampling/Sampling_Protocol.md) · [预选清单](dft_protocol/DFT_Input_Manifest.csv) · [覆盖比较](sampling/Sampling_Statistics.md)
- 验证 [代理偏差](mlip_dft_comparison/Prediction_Bias_Report.md) · [历史权重](mattergpt/Checkpoint_Audit.md) · [生成和 Q 分级](mattergpt/Generation_Protocol.md)
- 完整性 [预设](prereg.md) · [输入身份](audit/hash_verification.json) · [交付 SHA](FILES_SHA256SUMS)

## 复核

src/env.sh 是 CPU 执行配置。新目录复跑顺序为 inventory_dft.sh、structure_audit.py、native_lineage.py、build_ledger.py、sample_design.py、pilot_geometry.py、checkpoints.py。结构审计需要把已锁 SHA 的公开 .gz 解压到新目录 runtime/reference.lmdb，原始数据库打开为只读。该派生缓存可以从源再生。verify_delivery.py 校验所有主要表、技术和 A20 样本不重叠及归档哈希。
