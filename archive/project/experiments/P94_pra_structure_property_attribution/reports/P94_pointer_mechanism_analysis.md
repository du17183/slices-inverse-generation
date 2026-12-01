# P94 Pointer 机制回算

【已直接核查】128 个冻结留出结构/Seed 的端点真值、声明输入位置、候选掩码与归一化概率一致。同 Seed 四臂比较相同教师前缀。NTP 是融合之后的全词表得分，PRA 的裸指针只在可见节点间排名。普通模型的指针列无定义，历史 NTP Top-5 缺失。此处 Top-k Recall 指一个端点真值进入候选 Top-k。

| 方法 | 分层 | 引用数 | NTP Top1% | NTP Top3% | 不可寻址% | 非索引% | 指针Top1% | 指针Top3% | 指针Top5% | 熵 nats | 熵/log(n) | 指针最高概率% | 均匀Top1% | Gate% | Gate方差 | 开启−关闭真值pp | 开启−逆序真值pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MLE | 0–32 | 6873 | 73.69 | 86.98 | 0.04 | 1.48 | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE |
| MLE | 33–64 | 7627 | 78.10 | 90.11 | 0.01 | 0.08 | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE |
| MLE | 65–96 | 6064 | 76.33 | 89.13 | 0.05 | 0.16 | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE |
| MLE | 97–128 | 3884 | 74.13 | 87.62 | 0.00 | 0.33 | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE |
| MLE | >128 | 7128 | 68.01 | 86.20 | 0.00 | 0.33 | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE |
| MLE | >96 | 11012 | 70.15 | 86.69 | 0.00 | 0.33 | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE |
| K2 | 0–32 | 6873 | 73.82 | 86.41 | 0.06 | 1.64 | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE |
| K2 | 33–64 | 7627 | 77.32 | 89.46 | 0.01 | 0.09 | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE |
| K2 | 65–96 | 6064 | 75.57 | 89.17 | 0.08 | 0.34 | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE |
| K2 | 97–128 | 3884 | 72.27 | 87.52 | 0.00 | 0.46 | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE |
| K2 | >128 | 7128 | 66.32 | 84.73 | 0.00 | 0.38 | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE |
| K2 | >96 | 11012 | 68.39 | 85.70 | 0.00 | 0.41 | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE |
| PRA-MLE | 0–32 | 6873 | 73.56 | 87.04 | 0.04 | 1.48 | 48.14 | 75.06 | 86.29 | 1.2940 | 0.6074 | 50.82 | 14.65 | 5.29 | 0.0116 | -0.20 | 0.57 |
| PRA-MLE | 33–64 | 7627 | 78.22 | 90.27 | 0.03 | 0.08 | 35.82 | 65.24 | 77.91 | 1.4757 | 0.6402 | 44.90 | 11.73 | 3.25 | 0.0058 | -0.22 | 0.32 |
| PRA-MLE | 65–96 | 6064 | 76.56 | 89.41 | 0.05 | 0.16 | 22.04 | 44.49 | 59.72 | 1.6847 | 0.6812 | 38.78 | 9.82 | 3.10 | 0.0048 | -0.25 | 0.30 |
| PRA-MLE | 97–128 | 3884 | 73.84 | 87.64 | 0.00 | 0.28 | 10.09 | 26.43 | 42.46 | 1.8354 | 0.6925 | 35.13 | 7.60 | 3.38 | 0.0050 | -0.21 | 0.39 |
| PRA-MLE | >128 | 7128 | 68.31 | 86.34 | 0.00 | 0.44 | 8.61 | 25.78 | 43.23 | 1.8468 | 0.6656 | 35.23 | 6.46 | 4.06 | 0.0059 | -0.23 | 0.54 |
| PRA-MLE | >96 | 11012 | 70.24 | 86.79 | 0.00 | 0.39 | 9.13 | 26.01 | 42.95 | 1.8428 | 0.6750 | 35.20 | 6.86 | 3.82 | 0.0056 | -0.23 | 0.49 |
| PRA-K2 | 0–32 | 6873 | 73.62 | 86.54 | 0.03 | 1.64 | 49.04 | 75.00 | 86.90 | 1.3315 | 0.6247 | 48.78 | 14.65 | 6.83 | 0.0213 | -0.24 | 0.75 |
| PRA-K2 | 33–64 | 7627 | 77.67 | 89.28 | 0.03 | 0.08 | 30.37 | 68.32 | 82.15 | 1.4661 | 0.6391 | 44.45 | 11.73 | 3.89 | 0.0092 | -0.23 | 0.42 |
| PRA-K2 | 65–96 | 6064 | 75.74 | 89.29 | 0.03 | 0.34 | 19.19 | 55.18 | 73.79 | 1.6804 | 0.6867 | 38.16 | 9.82 | 3.99 | 0.0085 | -0.27 | 0.45 |
| PRA-K2 | 97–128 | 3884 | 72.12 | 87.41 | 0.00 | 0.43 | 15.81 | 42.54 | 62.74 | 1.8747 | 0.7106 | 33.68 | 7.60 | 4.16 | 0.0082 | -0.22 | 0.56 |
| PRA-K2 | >128 | 7128 | 66.45 | 85.20 | 0.00 | 0.39 | 12.56 | 34.18 | 56.10 | 1.8584 | 0.6713 | 34.70 | 6.46 | 5.74 | 0.0108 | -0.27 | 0.89 |
| PRA-K2 | >96 | 11012 | 68.42 | 85.96 | 0.00 | 0.41 | 13.70 | 37.11 | 58.43 | 1.8641 | 0.6851 | 34.34 | 6.86 | 5.19 | 0.0100 | -0.25 | 0.77 |

## 可见节点数

| 方法 | 分层 | 引用数 | NTP Top1% | NTP Top3% | 不可寻址% | 非索引% | 指针Top1% | 指针Top3% | 指针Top5% | 熵 nats | 熵/log(n) | 指针最高概率% | 均匀Top1% | Gate% | Gate方差 | 开启−关闭真值pp | 开启−逆序真值pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PRA-MLE | 1–5 | 3950 | 96.72 | 99.77 | 0.07 | 0.66 | 62.64 | 97.49 | 100.00 | 0.8455 | 0.6288 | 64.37 | 27.08 | 0.06 | 0.0000 | -0.02 | 0.02 |
| PRA-MLE | 6–10 | 6970 | 85.01 | 96.83 | 0.00 | 0.73 | 32.41 | 64.04 | 84.96 | 1.3600 | 0.6432 | 47.36 | 12.28 | 1.36 | 0.0017 | -0.17 | 0.28 |
| PRA-MLE | 11–15 | 8626 | 71.74 | 88.78 | 0.06 | 0.60 | 20.23 | 41.62 | 58.25 | 1.6431 | 0.6441 | 40.46 | 7.84 | 4.12 | 0.0063 | -0.33 | 0.57 |
| PRA-MLE | 16–20 | 12030 | 62.05 | 78.92 | 0.00 | 0.27 | 15.83 | 31.54 | 44.32 | 1.9673 | 0.6734 | 31.67 | 5.41 | 6.40 | 0.0110 | -0.25 | 0.55 |
| PRA-K2 | 1–5 | 3950 | 96.50 | 99.65 | 0.06 | 0.76 | 54.04 | 96.11 | 100.00 | 0.8675 | 0.6483 | 62.79 | 27.08 | 0.39 | 0.0008 | -0.07 | 0.12 |
| PRA-K2 | 6–10 | 6970 | 84.88 | 96.54 | 0.03 | 0.84 | 31.25 | 68.25 | 88.53 | 1.3869 | 0.6564 | 44.96 | 12.28 | 2.79 | 0.0071 | -0.25 | 0.61 |
| PRA-K2 | 11–15 | 8626 | 70.61 | 88.03 | 0.03 | 0.73 | 22.61 | 50.13 | 69.55 | 1.7192 | 0.6740 | 37.76 | 7.84 | 5.81 | 0.0140 | -0.36 | 0.82 |
| PRA-K2 | 16–20 | 12030 | 60.63 | 77.92 | 0.00 | 0.27 | 17.43 | 41.00 | 58.51 | 1.9224 | 0.6587 | 32.94 | 5.41 | 7.24 | 0.0158 | -0.23 | 0.65 |

## 结构事件与同权重读出

| 方法 | 分层 | 引用数 | NTP Top1% | NTP Top3% | 不可寻址% | 非索引% | 指针Top1% | 指针Top3% | 指针Top5% | 熵 nats | 熵/log(n) | 指针最高概率% | 均匀Top1% | Gate% | Gate方差 | 开启−关闭真值pp | 开启−逆序真值pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PRA-MLE | U | 15788 | 94.90 | 99.87 | 0.00 | 1.02 | 31.90 | 50.93 | 59.38 | 1.8140 | 0.7322 | 34.96 | 10.30 | 0.03 | 0.0000 | -0.02 | 0.00 |
| PRA-MLE | V | 15788 | 53.30 | 76.50 | 0.05 | 0.00 | 21.20 | 48.50 | 68.73 | 1.3952 | 0.5741 | 48.27 | 10.30 | 7.70 | 0.0107 | -0.43 | 0.86 |
| PRA-K2 | U | 15788 | 93.99 | 99.83 | 0.00 | 1.15 | 32.53 | 64.02 | 78.00 | 1.8496 | 0.7459 | 33.36 | 10.30 | 0.05 | 0.0000 | -0.03 | 0.00 |
| PRA-K2 | V | 15788 | 52.39 | 75.21 | 0.04 | 0.02 | 20.42 | 48.73 | 68.61 | 1.3841 | 0.5763 | 47.95 | 10.30 | 9.96 | 0.0193 | -0.46 | 1.24 |

| Seed | 方法 | 角色 | 投影键 L2 | 可见键余弦 | NTP对 Gate% | NTP错 Gate% | 指针对 Gate% | 指针错 Gate% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 9301 | PRA-MLE | all | 9.224 | 0.3020 | 1.014 | 9.300 | 1.479 | 3.688 |
| 9301 | PRA-MLE | U | 9.093 | 0.2322 | 0.024 | 0.082 | 0.007 | 0.036 |
| 9301 | PRA-MLE | V | 9.356 | 0.3719 | 2.724 | 10.342 | 3.578 | 6.895 |
| 9302 | PRA-MLE | all | 9.287 | 0.3105 | 1.394 | 13.051 | 2.317 | 5.179 |
| 9302 | PRA-MLE | U | 8.934 | 0.2422 | 0.030 | 0.149 | 0.011 | 0.047 |
| 9302 | PRA-MLE | V | 9.640 | 0.3788 | 3.850 | 14.438 | 5.655 | 9.705 |
| 9303 | PRA-MLE | all | 8.854 | 0.3203 | 1.353 | 11.609 | 1.873 | 4.877 |
| 9303 | PRA-MLE | U | 8.401 | 0.2475 | 0.024 | 0.064 | 0.010 | 0.035 |
| 9303 | PRA-MLE | V | 9.307 | 0.3931 | 3.765 | 12.846 | 4.942 | 8.911 |
| 9301 | PRA-K2 | all | 9.147 | 0.3446 | 1.584 | 13.851 | 2.742 | 5.602 |
| 9301 | PRA-K2 | U | 9.171 | 0.2916 | 0.040 | 0.074 | 0.031 | 0.048 |
| 9301 | PRA-K2 | V | 9.123 | 0.3976 | 4.300 | 15.664 | 7.104 | 10.259 |
| 9302 | PRA-K2 | all | 8.915 | 0.3593 | 1.784 | 14.111 | 3.034 | 5.809 |
| 9302 | PRA-K2 | U | 8.594 | 0.3000 | 0.045 | 0.088 | 0.025 | 0.057 |
| 9302 | PRA-K2 | V | 9.237 | 0.4185 | 4.918 | 15.853 | 7.651 | 10.780 |
| 9303 | PRA-K2 | all | 8.878 | 0.3532 | 1.768 | 14.016 | 2.868 | 5.896 |
| 9303 | PRA-K2 | U | 8.636 | 0.3021 | 0.052 | 0.070 | 0.032 | 0.063 |
| 9303 | PRA-K2 | V | 9.119 | 0.4044 | 4.894 | 15.735 | 7.509 | 10.798 |

【已直接核查】大候选集合的裸指针 Top-1 更低，原始熵随支持规模增大。归一化熵和均匀命中率显示部分下降来自候选数本身。距离×候选交叉表也保存，长距离裸指针变弱不等于原模型丢失长距信息。PRA−MLE 的融合 >96 Top-1 仅 **+0.09 pp**，PRA-K2−K2 **+0.03 pp**。K2 加到 PRA 后，裸指针 >96 Top-1 从 **9.13% 到 13.70%**，其三 Seed 差为 **+4.57 pp**（95% CI [−0.65, +9.80]），融合 >96 Top-1 却 **−1.82 pp**（[−2.41, −1.23]）。两种读出衡量不同的概率，裸指针排序改善未传递给实际生成头。

【已直接核查】同权重关闭指针后，原冻结教师前缀端点的平均真值概率回升。可见键逆序使真值概率进一步下降。这两项说明可见节点的身份可被利用，原融合的平均端点分布依然弱于主干。U 与 V 的 Gate 差异跨三个 Seed 出现，V 更高。PRA-MLE 的 U/V 平均 Gate 约 **0.030% / 7.70%**，PRA-K2 约 **0.047% / 9.96%**。方向证据只对应记录中的 U/V，元素声明、周期标签、EOS 等位置的原始 Gate 未保存。

【当前无法识别】未保存完整主干 Hidden State、Query 张量或属性置换后的裸指针分布。现有投影 Key 范数和余弦可用于描述相似度，无法分离位置衰减、Query 错配及未观测混杂。指针路由本身对合法端点做凸混合，同时等比缩小非指针词的原始概率。P92 自由前缀中边阶段被 C2 拒绝的 EOS 为 **1,855→281**，第二端点超出候选字典仅 **39→33**。V 阶段的 C2 支持本来就是端点，EOS 会被 C2 屏蔽。教师前缀中可与 EOS 竞争的 U 门很小。P92 线索无法区分已训练主干、自由前缀分布变化和门控的直接因果作用。

[逐 Seed 615 行机制表](P94_pointer_distance_results.csv) · [原始 PRA 混合实现](../../P92_structured_transformer_architecture/src/models92.py:169) · [P92 历史前缀回放](../../P93_pra_k2_synergy_validation/reports/P93_historical_PRA_attribution.md)
