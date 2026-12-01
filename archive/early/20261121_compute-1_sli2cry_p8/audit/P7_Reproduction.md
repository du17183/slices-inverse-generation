# P6/P7 冻结复核

【已直接核查】读取 P6 梯度、优化对照及 P7 根因、梯度、几何、性能、最终决策原报告，并重新按两轮 SHA256 清单核验。复用 P7 已归档的原生 context 作为 P6 48 和 P7 困难 40 的共同输入。目标、原生构造、边界和停止设置固定。仅在 P8 的独立目录运行计算与记录。[P6 原始梯度](../../20261121_compute-1_sli2cry_p6/reports/P6_Gradient_Report.md) · [P6 原始对照](../../20261121_compute-1_sli2cry_p6/reports/P6_Optimization_Report.md) · [P7 根因](../../20261121_compute-1_sli2cry_p7/reports/P7_Root_Cause_Report.md) · [P7 梯度](../../20261121_compute-1_sli2cry_p7/reports/P7_Gradient_Report.md) · [P7 几何](../../20261121_compute-1_sli2cry_p7/reports/P7_Geometry_Quality_Report.md) · [P7 性能](../../20261121_compute-1_sli2cry_p7/reports/P7_Performance_Report.md) · [P7 STOP](../../20261121_compute-1_sli2cry_p7/reports/P7_GO_STOP_Decision.md)

mp-998786 的 A0/A1/A2 各独立重跑 5 次，终态 x 对 P7 文档原始数组最大差为 0，轨迹哈希在各臂内一致。P7 的护栏从保存的鞍点重跑时也证实同一修复。这为后续的同预算模块比较提供了入口。[根因日志](../root_cause/mp_998786_reproduction.csv) · [复现摘要](../root_cause/reproduction_receipt.json) · [SHA来源](source_manifest.json)

