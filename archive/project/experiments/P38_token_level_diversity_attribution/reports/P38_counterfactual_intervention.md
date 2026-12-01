# P38 固定合法动作的受控干预

【已直接核查】按事前规定选 90 个独立历史请求前缀，涵盖九个权重和五类事件，每 checkpoint 每事件两处，分别是高集中与相对高熵。选择时不读取后缀结构标签。保存 F0 历史动作，并强制支持集中的一至两个不同动作；另外两个确定派生的独立后缀种子在各动作间复用。每组继续使用同一个冻结 C2 支持集规则和采样超参。采样分布使用逆 CDF 共享 Uniform，只对新的后缀定义配对。未重放原历史后缀的 RNG 个体。模型前向在所有动作首步与历史同前缀 q 的最大误差 8.34e-07，支持集 442/442 一致，并校验了前缀和动作完全保留。[锁定选择](../data/counterfactual_selection.json) · [原始分支/结构](../runs/intervention) · [工程回执](../data/intervention_receipt.json)

| 事件 | 前缀 | 分支 | 合理 | 重构成功 | 三端齐全前缀 | 覆盖权重 | 同后缀噪声距离 | F0 独立重抽 | 超出重抽的主差 | 辅助角差 | BH q | 合理率差 | 同噪声结构等价/有效对 | P39 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Node | 18 | 90 | 66 | 66 | 11 | 8 | +0.279 [+0.236, +0.322] | +0.237 [+0.196, +0.278] | +0.026 [-0.018, +0.070] | -0.041 [-0.091, +0.008] | 0.3364 | -0.056 [-0.153, +0.042] | 0/34 | False |
| U | 18 | 82 | 48 | 48 | 11 | 8 | +0.094 [+0.086, +0.102] | +0.085 [+0.053, +0.117] | +0.018 [-0.021, +0.056] | +0.053 [+0.018, +0.088] | 0.5087 | -0.042 [-0.083, +0.000] | 0/25 | False |
| V | 18 | 90 | 80 | 81 | 14 | 8 | +0.073 [+0.059, +0.086] | +0.051 [+0.035, +0.066] | +0.006 [-0.001, +0.013] | +0.012 [+0.004, +0.020] | 0.1306 | +0.069 [+0.028, +0.111] | 0/45 | False |
| Periodic | 18 | 90 | 54 | 54 | 11 | 7 | +0.052 [+0.041, +0.063] | +0.042 [+0.032, +0.052] | +0.010 [+0.001, +0.018] | +0.024 [+0.015, +0.032] | 0.0010 | -0.028 [-0.083, +0.028] | 0/30 | False |
| EOS | 18 | 90 | 88 | 88 | 18 | 9 | +0.059 [+0.042, +0.076] | +0.025 [+0.012, +0.038] | +0.033 [+0.016, +0.051] | +0.027 [+0.008, +0.047] | 0.0010 | -0.028 [-0.056, +0.000] | 0/52 | True |

【由数据推断】同噪声比只计算两端都合理。主差为 D(A_j,F0_{1−j}) − D(F0_j,F0_{1−j})，要求三个端点都合理，并先在前缀内部平均。95% 区间按 checkpoint 之内的独立 Prefix 重抽，5,000 次。五类采用 BH。双端或三端不全的分支仍在全体分母和合理率比较，指纹距离不虚构。额外给出失败时有效几何距离按零计的质量加权结果。原动作自身两次重抽可产生不同几何，故单个 Token 的强制替换能改变某些具体输出，但比较需扣除本来就会出现的后缀变化。

| 事件 | 失败类型（含原动作） | 替代臂不合理数 | 失败计零的几何差 | 各权重主差（样本数见 JSON） |
| --- | --- | --- | --- | --- |
| Node | {'EOS_MISSING': 5, 'FULL_ENDPOINT': 66, 'RECONSTRUCTION_FAIL': 15, 'NATIVE_GRAPH_REJECTED': 3, 'NO_REFINED_ENDPOINT': 1} | 15 | +0.009 [-0.022, +0.039] | bandgap_seed42 +0.090, bandgap_seed43 +0.025, bandgap_seed44 +0.034, eform_seed42 +0.157, eform_seed44 -0.073, joint_seed42 +0.056, joint_seed43 -0.067, joint_seed44 +0.076 |
| U | {'FULL_ENDPOINT': 48, 'RECONSTRUCTION_FAIL': 24, 'NATIVE_GRAPH_REJECTED': 3, 'EOS_MISSING': 7} | 21 | +0.010 [-0.015, +0.035] | bandgap_seed42 +0.011, bandgap_seed43 +0.020, bandgap_seed44 +0.010, eform_seed42 +0.002, eform_seed44 +0.111, joint_seed42 -0.018, joint_seed43 -0.037, joint_seed44 -0.013 |
| V | {'FULL_ENDPOINT': 81, 'RECONSTRUCTION_FAIL': 6, 'NO_REFINED_ENDPOINT': 3} | 4 | +0.011 [+0.003, +0.019] | bandgap_seed42 +0.013, bandgap_seed43 +0.012, bandgap_seed44 +0.001, eform_seed42 +0.035, eform_seed43 -0.029, eform_seed44 -0.000, joint_seed42 +0.015, joint_seed44 +0.011 |
| Periodic | {'FULL_ENDPOINT': 54, 'RECONSTRUCTION_FAIL': 30, 'EOS_MISSING': 5, 'NATIVE_GRAPH_REJECTED': 1} | 23 | +0.005 [-0.002, +0.012] | bandgap_seed42 -0.006, bandgap_seed43 -0.007, bandgap_seed44 +0.002, eform_seed42 -0.004, eform_seed43 +0.026, eform_seed44 +0.036, joint_seed42 +0.005 |
| EOS | {'FULL_ENDPOINT': 88, 'NATIVE_GRAPH_REJECTED': 2} | 2 | +0.031 [+0.013, +0.049] | bandgap_seed42 -0.028, bandgap_seed43 +0.019, bandgap_seed44 +0.036, eform_seed42 +0.017, eform_seed43 +0.125, eform_seed44 +0.037, joint_seed42 +0.007, joint_seed43 +0.024, joint_seed44 +0.064 |

每个替代词概率、后缀长度、首个 EOS、重构失败路径及 StructureMatcher 精确等价记录在数据表。U 与 V 选择位置分布不同，不能用两类点估计之差宣称其中一个普遍更重要。EOS 允许继续时，切换改变后续加边，具体可改变三维结构；几何净效应及是否达到门槛以此表为准。CPU 结构流水线使用 16 worker，冻结 P30 后端。[逐分支 CSV](../data/counterfactual_per_branch.csv) · [配对表](../data/counterfactual_pair_results.csv) · [前缀统计](../data/counterfactual_analysis.json) · [结构指纹](../data/counterfactual_fingerprints.npz)

【由数据推断】在冻结判定之后拆分 EOS 方向。原停止改继续覆盖 9 个前缀，超出重抽距离点估计 +0.056；原继续改停止覆盖 9 个前缀，点估计 +0.012。两方向使用不同前缀，规模小，不能比较为方向性因果优势。继续改另一条继续边有另表。此拆分不参与放行。[EOS 方向明细](../data/eos_direction_exploratory.json)
