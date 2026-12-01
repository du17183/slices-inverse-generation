# 周期成键秩、性质及混杂

**冻结目标不可识别。** 2,379 条原始 SLICES 的样本最大分量秩和合并秩均为 3。用同一个常数秩特征进行关联、四类分类或增量回归，无法估计秩的贡献。没有可计算的原始组间 p 值、区间或效应。一个混合分量标签 [3,0] 只够记录个例。 [分布](../periodic_rank/rank_distribution.csv) · [分量](../periodic_rank/component_statistics.csv)

**替代规则仅供敏感性。** 预先选 MinimumDistanceNN 为探索性对照。0–3 类为 1／10／84／2,284，低秩在 Train/Val/Test 为 81／6／8，Val 和 Test 中均只有秩 2。按化学体系、晶系、空间群、成分、晶体大小、配位度与元素对保存数据。用匿名经验式、spglib 空间群和 Wyckoff 组合近似原型，实际原型及化学键级未独立标注。最小类 n=1，不能给类内方差。画图合并折用于描述，不在此选择训练参数。 [按秩统计](../property_analysis/property_rank_statistics.csv) · [成分与配位](../periodic_rank/chemistry_by_rank.json) · [大小分层](../periodic_rank/stratification.csv) · [性质分布图](../property_analysis/figures/property_by_rank.pdf) · [组成图](../property_analysis/figures/composition_by_rank.pdf)

| 指标，低秩 0–2 减秩 3 | 原始 Train 差［95% CI］ | 控制元素比例 | 加尺寸和过渡金属 | 再加原型代理/晶系 | Test 原始差 |
| --- | --- | --- | --- | --- | --- |
| 形成能 eV/atom | −0.188 [−0.427, 0.057] | +0.189 [0.072, 0.304] | +0.189 [0.086, 0.303] | +0.158 [0.043, 0.280] | +0.558 [−0.178, 1.052] |
| 带隙 eV | +0.390 [0.093, 0.700] | −0.018 [−0.243, 0.200] | −0.020 [−0.245, 0.224] | −0.263 [−0.553, 0.005] | −0.345 [−0.829, 0.452] |

原始 CI 由 2,000 次结构 bootstrap 得出。原始 Train 的 Cliff δ 分别 −0.084 和 +0.220，固定分箱的经验重叠分别 0.851 和 0.723，Mann–Whitney 的探索性 p 分别 0.198 和 9.4×10⁻⁵。调整用 Train 内按化学体系分组的五折交叉拟合，Ridge 先残差化性质和低秩指示，再回归残差，按化学体系重抽 2,000 次给条件性区间。它们不覆盖所有稀有类重采样或模型选择的不确定性。性质差异探索多个口径，未用未校正 p 值作准入。

同化学体系只有 12 个 Train 分层同时含两组，各 13/18 低秩/高秩结构。形成能差 +0.025 [−0.067, 0.116]，带隙 +0.453 [−0.041, 1.053]。同约化式只有 1 个分层，无可估计区间。同原型代理分层 n=18，两个区间亦跨 0。**带隙的边际差不稳定，组成调整后消失。形成能有模型依赖的残差相关，原始估计、单独分层与留出预测均不支持把它当成稳定的增量信号。** 两者都不能解释为因果关系。 [混杂分析](../property_analysis/confounder_analysis.csv) · [分布重叠](../property_analysis/histogram_overlap.csv)

## 新样本预测

CPU 四类 logistic 用 Train 训练、Validation 的多类 Brier 选正则，Test 只作最终读出。M0 为性质，M1 加组成，M2 加原子数。把秩作为 M3 的输入用来预测秩会泄漏标签，故该任务不跑 M3。Test 八条秩 2 在所有模型中均被判为秩 3。按测试有样本的类别计算 balanced accuracy 为 0.498–0.500，macro-F1 为 0.490–0.491，Brier 0.0651–0.0703，top-label ECE 0.0084–0.0150。低 ECE 不能补救秩 2 recall=0/8。秩 0/1 recall 不可估计。对照包括 Train 类先验。

连续响应使用另一项已知条件作为 M0，以免将自身答案用作输入，M1 加元素比例、M2 加大小、M3 加替代秩 one-hot。Ridge 的正则由 Validation MAE 选择，每个测试样本做配对差。M3−M2 的 MAE 差按 Test 化学体系 bootstrap。

| 性质 | Test M2→M3 MAE | 配对 Δ［95% CI］ | Test M2→M3 RMSE | Test M2→M3 R² |
| --- | --- | --- | --- | --- |
| 形成能 eV/atom | 0.3046→0.3022 | −0.00240 [−0.00627, 0.00118] | 0.4146→0.4121 | 0.8308→0.8328 |
| 带隙 eV | 0.6606→0.6611 | +0.00047 [−0.00143, 0.00265] | 0.9426→0.9412 | 0.4509→0.4526 |

两项 MAE 的配对区间均跨 0。原始 SLICES 恒秩的 M3 在信息上与 M2 相同，未重复拟合求同一个数字。按折对 low vs 3 做 Fisher，给比率差及 Wilson 组合 CI，原始图和 EconNN 仅有常数类别，检验不适用。此处没有对外部均衡数据或其他成键合同下的结论。 [逐模型结果](../property_analysis/prediction_comparison.csv) · [训练与读出合同](../property_analysis/run_contract.json) · [分折稳定性](../periodic_rank/split_prevalence.csv)
