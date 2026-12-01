# P1.9｜轨道可辨识性与周期邻接扰动

**保留 M1-Reserve + 原生 SLI2Cry。精确轨道可辨识性 INCONCLUSIVE，边置信度优化准入 FAIL，学习式几何重建 NO-GO。**

2,379 个 CIF 完成标注，2,378 个进入表示不变周期图比较。裸图可重复输入有明确的轨道多重度歧义。精确 SG 加入后，独立测试集的 238 个输入全是单例，无法验证唯一性。

120 个原始 ID 的 304 个阶段对象共完成 29,140 个扰动。生成 S0 的稳定边在 0.010 Å 下平均存在 99.64%，目标边 AUROC 0.316、AP 0.643。相对简单距离的改善通过局部门槛，跨元素门槛未通过。首轮 PBC 镜像对齐错误已修复，二轮沿用相同资产、阈值及 RNG。GPU 使用量 0。

- [最终决定](reports/P19_final_research_decision.md)
- [节点与晶胞语义](reports/P19A_slices_node_orbit_semantics.md)
- [可辨识性、对照及反例](reports/P19A_orbit_identifiability.md)
- [周期扰动与预测分析](reports/P19B_coordinate_perturbation.md)
- [执行与复验](configs/reproduce.md) · [判据冻结](configs/preregistered.md) · [SHA256](FILES_SHA256SUMS)
