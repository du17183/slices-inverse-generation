# 请求级结构产出及相关性

C0/C2 分开拟合线性概率模型，按 reference condition crystal group 聚类。每个风险变量独立加到 Seed、生成检查点、晶系、长度和 log 长度控制后，系数是一个标准差变化的成功率差（乘 100 为百分点）。目标形成能恒 -1.0，温度、Top-k/p 固定，无可估计的系数。请求全部入账。无法定义分布（空 mask）时保留请求并标注该协变量缺失。唯一为原 P46 结构匹配的代表请求，不重跑几何匹配。区间未调整，Holm 家族为一个 decoder 的全部四结局×七诊断关联。

| 原策略 | 历史结局 | 变量 | 调整系数 [95% CI] | Holm p | 支持请求 | 条件晶体组 |
| --- | --- | --- | --- | --- | --- | --- |
| C0 | reconstruction | high_share | -0.3029 [-0.3195, -0.2864] | 0.00000 | 3000 | 50 |
| C0 | reconstruction | removed_r_sum | -0.1553 [-0.2205, -0.0900] | 0.00018 | 3000 | 50 |
| C0 | reconstruction | top1_count | -0.1602 [-0.2317, -0.0887] | 0.00029 | 3000 | 50 |
| C0 | reconstruction | top_p_change_count | -0.1276 [-0.1541, -0.1011] | 0.00000 | 3000 | 50 |
| C0 | reconstruction | sample_TV | -0.2168 [-0.3756, -0.0579] | 0.03217 | 3000 | 50 |
| C0 | reconstruction | U_V_ref_error | -0.3224 [-0.3364, -0.3083] | 0.00000 | 3000 | 50 |
| C0 | reconstruction | EOS_invalid_count | -0.4716 [-0.4744, -0.4688] | 0.00000 | 3000 | 50 |
| C0 | reasonable | high_share | -0.3023 [-0.3191, -0.2855] | 0.00000 | 3000 | 50 |
| C0 | reasonable | removed_r_sum | -0.1551 [-0.2204, -0.0899] | 0.00018 | 3000 | 50 |
| C0 | reasonable | top1_count | -0.1602 [-0.2316, -0.0887] | 0.00029 | 3000 | 50 |
| C0 | reasonable | top_p_change_count | -0.1274 [-0.1539, -0.1010] | 0.00000 | 3000 | 50 |
| C0 | reasonable | sample_TV | -0.2167 [-0.3755, -0.0579] | 0.03217 | 3000 | 50 |
| C0 | reasonable | U_V_ref_error | -0.3222 [-0.3362, -0.3082] | 0.00000 | 3000 | 50 |
| C0 | reasonable | EOS_invalid_count | -0.4714 [-0.4742, -0.4685] | 0.00000 | 3000 | 50 |
| C0 | unique | high_share | -0.1951 [-0.2232, -0.1669] | 0.00000 | 3000 | 50 |
| C0 | unique | removed_r_sum | -0.1211 [-0.1706, -0.0715] | 0.00013 | 3000 | 50 |
| C0 | unique | top1_count | -0.1375 [-0.1982, -0.0768] | 0.00028 | 3000 | 50 |
| C0 | unique | top_p_change_count | -0.0764 [-0.1052, -0.0476] | 0.00003 | 3000 | 50 |
| C0 | unique | sample_TV | -0.1835 [-0.3164, -0.0505] | 0.03217 | 3000 | 50 |
| C0 | unique | U_V_ref_error | -0.2796 [-0.2919, -0.2673] | 0.00000 | 3000 | 50 |
| C0 | unique | EOS_invalid_count | -0.4101 [-0.4228, -0.3975] | 0.00000 | 3000 | 50 |
| C0 | novel_unique | high_share | -0.0845 [-0.1152, -0.0539] | 0.00002 | 3000 | 50 |
| C0 | novel_unique | removed_r_sum | -0.0833 [-0.1152, -0.0513] | 0.00005 | 3000 | 50 |
| C0 | novel_unique | top1_count | -0.1109 [-0.1582, -0.0636] | 0.00018 | 3000 | 50 |
| C0 | novel_unique | top_p_change_count | -0.0201 [-0.0478, +0.0077] | 0.15211 | 3000 | 50 |
| C0 | novel_unique | sample_TV | -0.1429 [-0.2438, -0.0420] | 0.03217 | 3000 | 50 |
| C0 | novel_unique | U_V_ref_error | -0.2313 [-0.2428, -0.2199] | 0.00000 | 3000 | 50 |
| C0 | novel_unique | EOS_invalid_count | -0.3380 [-0.3551, -0.3208] | 0.00000 | 3000 | 50 |
| C2 | reconstruction | high_share | -0.0334 [-0.0427, -0.0242] | 0.00000 | 3000 | 50 |
| C2 | reconstruction | removed_r_sum | -0.0644 [-0.0797, -0.0491] | 0.00000 | 3000 | 50 |
| C2 | reconstruction | top1_count | -0.0625 [-0.0778, -0.0472] | 0.00000 | 3000 | 50 |
| C2 | reconstruction | top_p_change_count | -0.0683 [-0.0799, -0.0566] | 0.00000 | 3000 | 50 |
| C2 | reconstruction | sample_TV | -0.0547 [-0.0670, -0.0423] | 0.00000 | 3000 | 50 |
| C2 | reconstruction | U_V_ref_error | 不适用 | — | — | 50 |
| C2 | reconstruction | EOS_invalid_count | 不适用 | — | — | 50 |
| C2 | reasonable | high_share | -0.0329 [-0.0424, -0.0234] | 0.00000 | 3000 | 50 |
| C2 | reasonable | removed_r_sum | -0.0648 [-0.0803, -0.0494] | 0.00000 | 3000 | 50 |
| C2 | reasonable | top1_count | -0.0630 [-0.0786, -0.0474] | 0.00000 | 3000 | 50 |
| C2 | reasonable | top_p_change_count | -0.0686 [-0.0804, -0.0569] | 0.00000 | 3000 | 50 |
| C2 | reasonable | sample_TV | -0.0554 [-0.0675, -0.0432] | 0.00000 | 3000 | 50 |
| C2 | reasonable | U_V_ref_error | 不适用 | — | — | 50 |
| C2 | reasonable | EOS_invalid_count | 不适用 | — | — | 50 |
| C2 | unique | high_share | +0.0900 [+0.0639, +0.1161] | 0.00000 | 3000 | 50 |
| C2 | unique | removed_r_sum | -0.0531 [-0.0636, -0.0425] | 0.00000 | 3000 | 50 |
| C2 | unique | top1_count | -0.0536 [-0.0643, -0.0428] | 0.00000 | 3000 | 50 |
| C2 | unique | top_p_change_count | -0.0474 [-0.0602, -0.0346] | 0.00000 | 3000 | 50 |
| C2 | unique | sample_TV | -0.0314 [-0.0480, -0.0149] | 0.00113 | 3000 | 50 |
| C2 | unique | U_V_ref_error | 不适用 | — | — | 50 |
| C2 | unique | EOS_invalid_count | 不适用 | — | — | 50 |
| C2 | novel_unique | high_share | +0.2146 [+0.1866, +0.2426] | 0.00000 | 3000 | 50 |
| C2 | novel_unique | removed_r_sum | -0.0385 [-0.0521, -0.0249] | 0.00000 | 3000 | 50 |
| C2 | novel_unique | top1_count | -0.0416 [-0.0533, -0.0299] | 0.00000 | 3000 | 50 |
| C2 | novel_unique | top_p_change_count | -0.0222 [-0.0465, +0.0020] | 0.14269 | 3000 | 50 |
| C2 | novel_unique | sample_TV | -0.0015 [-0.0272, +0.0242] | 0.90571 | 3000 | 50 |
| C2 | novel_unique | U_V_ref_error | 不适用 | — | — | 50 |
| C2 | novel_unique | EOS_invalid_count | 不适用 | — | — | 50 |

因条件及模型相同的重复请求可能相关，这些结果至多描述压力、非法覆盖错误和终点关联，不能把不同结构候选的结果视为独立的训练 Seed 实验。

[回归 JSON](../data/sequence_level_association.json) · [冻结产出归因](P55_generation_benefit_attribution.md)
