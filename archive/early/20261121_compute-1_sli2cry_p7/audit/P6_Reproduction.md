# P6 冻结资料复核

【已直接核查】P6 91 个交付哈希在执行前重新校验。读取原结果、原始快照、独立端点回算和目标公式。48 个既有对照沿用相同 `solver_inputs.jsonl.gz`，每个快照恰含原生 x、约束盒、停止设置、cycle/cocycle 矩阵、固定 GFN-FF 目标、角权重、周期平移与坐标映射数据。新增 96 条小样本覆盖校准、验证、困难集，调用原生到 Stage 2 边界，校对 SLICES 名称与原运行哈希。守护版本只在新目录中运行。[P6 方法与异常](../../20261121_compute-1_sli2cry_p6/reports/P6_Optimization_Report.md) · [P6 原始快照](../../20261121_compute-1_sli2cry_p6/profiling/solver_inputs.jsonl.gz) · [源码清单](source_manifest.json)

同一变量到结构的还原和 Pymatgen 距离规则用于所有实验。根因 A0 和 A1 的最终 x 相对 P6 源记录最大差均为 0，原目标差均为 0。无证据表明输入几何、GFN-FF、邻居表、Stage 2 目标或最终映射错配。这些模块的统一性依赖本批的冻结输入和数值复查。[复现实值](../root_cause/summary.json) · [参数](../sgal/configs/root_cause.json)

P6 的“最接近原生末点”是对保存的终值按边界宽度向内截取 0.1% 后得到的评估点，两处 P7 诊断使用同一输入重建。匹配用原 P6 的 ltol=0.2、stol=0.3、angle_tol=5。在这种容差内，变量、最短距离和目标仍可变化。[参考误差测试](../../20261121_compute-1_sli2cry_p6/gradients/gradient_validation.csv)

