# P95 同一 SLICES 的 CPU 配对回放

【已直接核查】运行前封存 24 个配对、48 条独立历史 SLICES。执行两轮共 **96 次** CPU 回放。原历史有 24 个 CIF，**24/24** 输入两轮均恢复 CIF。两轮终态状态一致 48/48，同时与原正式状态一致 48/48。两轮 CIF 逐位同 SHA 24 个，双向 E3 同结构 24 个。两轮均与历史 E3 匹配 24 个。这里的匹配只检验冻结几何容差，单版本重复不能证明跨主机逐位确定性。

| 配对类型 | SLICES | 原CIF | 重复1 CIF | 重复2 CIF | 状态一致 | CIF SHA重复逐位 | 有同输入双精度证书复核次数 | 后端版本敏感 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PRA_ONLY | 12 | 6 | 6 | 6 | 12 | 6 | 20 | NOT AVAILABLE |
| BASE_ONLY | 12 | 6 | 6 | 6 | 12 | 6 | 20 | NOT AVAILABLE |
| BOTH_PASS | 12 | 12 | 12 | 12 | 12 | 12 | 24 | NOT AVAILABLE |
| BOTH_FAIL | 12 | 0 | 0 | 0 | 12 | 0 | 14 | NOT AVAILABLE |

【已直接核查】回放中原尺寸错误且复现不相容数组的记录 **30**。P75 的状态计数为 `{'NOT_RUN': 64, 'PARAMETERIZED_RECONSTRUCTION': 32}`，对无外部几何锚的断连图保留参数族，无唯一 CIF。每个采样输入保存 Parser SHA、原生接受、矩阵、阶段、L-BFGS-B、最终 CIF、精修结果和 CPU 时间。没有改写归档端点。

| 矩阵组 | 重复数 | 最大 κ2 | 最大 FP32 相对残差 | 最大 FP64 相对残差 | FP32/FP64 弧最大差 |
| --- | --- | --- | --- | --- | --- |
| 原 RHS 已相容 | 48 | 37.706 | 3.88e-08 | 1.2e-15 | 5.94e-08 |
| 独立诊断相容 RHS | 30 | 21.338 | 5.17e-08 | 1.49e-15 | 5.95e-08 |

【当前无法识别】相容系统的双精度计算只验证弧，不能消除 RHS 行数错误。未把 GFN-FF、精修及几何阈值改用另一精度。没有第二版同一完整后端的因果对照，也没有改变初始化 RNG。数学上欠定与精度检验分开。

【已直接核查】持久化 CPU 日志记录 6 个单线程 worker，持久批墙钟 78.7s（包括本次启动，先前已完成的冷启动收据复用），函数 CPU 时间合计 278.9s，状态 {'FULL_ENDPOINT': 48, 'RECONSTRUCTION_FAIL': 48}。一次冷启动批被中止后继续，已保留日志。正式复核禁用终态 OAM-L 形成能预测，只调用原 OAM-S 改变几何。它保持计算路径到最终几何，终态评价器异常不在本合同内。

| 组 | 侧 | 历史轮次 | Seed | 方法 | 分量 | 原状态 | 两次状态 | Parser相同 | 两次SHA | 两次E3 | 与历史E3 | 与历史SHA |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BASE_ONLY_01 | BASE | 92 | 9201 | MLE | 1 | FULL_ENDPOINT | FULL_ENDPOINT/FULL_ENDPOINT | True | True | True | [True, True] | [True, True] |
| BASE_ONLY_01 | PRA | 92 | 9201 | PRA-MLE | 1 | RECONSTRUCTION_FAIL | RECONSTRUCTION_FAIL/RECONSTRUCTION_FAIL | True | None | None | [None, None] | [None, None] |
| BASE_ONLY_02 | BASE | 93 | 9301 | K2 | 1 | FULL_ENDPOINT | FULL_ENDPOINT/FULL_ENDPOINT | True | True | True | [True, True] | [True, True] |
| BASE_ONLY_02 | PRA | 93 | 9301 | PRA-K2 | 2 | RECONSTRUCTION_FAIL | RECONSTRUCTION_FAIL/RECONSTRUCTION_FAIL | True | None | None | [None, None] | [None, None] |
| BASE_ONLY_03 | BASE | 93 | 9302 | K2 | 1 | FULL_ENDPOINT | FULL_ENDPOINT/FULL_ENDPOINT | True | True | True | [True, True] | [True, True] |
| BASE_ONLY_03 | PRA | 93 | 9302 | PRA-K2 | 2 | RECONSTRUCTION_FAIL | RECONSTRUCTION_FAIL/RECONSTRUCTION_FAIL | True | None | None | [None, None] | [None, None] |
| BASE_ONLY_04 | BASE | 93 | 9303 | MLE | 1 | FULL_ENDPOINT | FULL_ENDPOINT/FULL_ENDPOINT | True | True | True | [True, True] | [True, True] |
| BASE_ONLY_04 | PRA | 93 | 9303 | PRA-MLE | 2 | RECONSTRUCTION_FAIL | RECONSTRUCTION_FAIL/RECONSTRUCTION_FAIL | True | None | None | [None, None] | [None, None] |
| BASE_ONLY_05 | BASE | 93 | 9303 | MLE | 1 | FULL_ENDPOINT | FULL_ENDPOINT/FULL_ENDPOINT | True | True | True | [True, True] | [True, True] |
| BASE_ONLY_05 | PRA | 93 | 9303 | PRA-MLE | 3 | RECONSTRUCTION_FAIL | RECONSTRUCTION_FAIL/RECONSTRUCTION_FAIL | True | None | None | [None, None] | [None, None] |
| BASE_ONLY_06 | BASE | 93 | 9301 | MLE | 1 | FULL_ENDPOINT | FULL_ENDPOINT/FULL_ENDPOINT | True | True | True | [True, True] | [True, True] |
| BASE_ONLY_06 | PRA | 93 | 9301 | PRA-MLE | 1 | RECONSTRUCTION_FAIL | RECONSTRUCTION_FAIL/RECONSTRUCTION_FAIL | True | None | None | [None, None] | [None, None] |
| BOTH_FAIL_01 | BASE | 92 | 9201 | MLE | 2 | RECONSTRUCTION_FAIL | RECONSTRUCTION_FAIL/RECONSTRUCTION_FAIL | True | None | None | [None, None] | [None, None] |
| BOTH_FAIL_01 | PRA | 92 | 9201 | PRA-MLE | 2 | RECONSTRUCTION_FAIL | RECONSTRUCTION_FAIL/RECONSTRUCTION_FAIL | True | None | None | [None, None] | [None, None] |
| BOTH_FAIL_02 | BASE | 93 | 9301 | MLE | 1 | RECONSTRUCTION_FAIL | RECONSTRUCTION_FAIL/RECONSTRUCTION_FAIL | True | None | None | [None, None] | [None, None] |
| BOTH_FAIL_02 | PRA | 93 | 9301 | PRA-MLE | 2 | RECONSTRUCTION_FAIL | RECONSTRUCTION_FAIL/RECONSTRUCTION_FAIL | True | None | None | [None, None] | [None, None] |
| BOTH_FAIL_03 | BASE | 93 | 9302 | K2 | 1 | RECONSTRUCTION_FAIL | RECONSTRUCTION_FAIL/RECONSTRUCTION_FAIL | True | None | None | [None, None] | [None, None] |
| BOTH_FAIL_03 | PRA | 93 | 9302 | PRA-K2 | 1 | RECONSTRUCTION_FAIL | RECONSTRUCTION_FAIL/RECONSTRUCTION_FAIL | True | None | None | [None, None] | [None, None] |
| BOTH_FAIL_04 | BASE | 93 | 9303 | MLE | 2 | RECONSTRUCTION_FAIL | RECONSTRUCTION_FAIL/RECONSTRUCTION_FAIL | True | None | None | [None, None] | [None, None] |
| BOTH_FAIL_04 | PRA | 93 | 9303 | PRA-MLE | 2 | RECONSTRUCTION_FAIL | RECONSTRUCTION_FAIL/RECONSTRUCTION_FAIL | True | None | None | [None, None] | [None, None] |
| BOTH_FAIL_05 | BASE | 93 | 9301 | MLE | 4 | RECONSTRUCTION_FAIL | RECONSTRUCTION_FAIL/RECONSTRUCTION_FAIL | True | None | None | [None, None] | [None, None] |
| BOTH_FAIL_05 | PRA | 93 | 9301 | PRA-MLE | 3 | RECONSTRUCTION_FAIL | RECONSTRUCTION_FAIL/RECONSTRUCTION_FAIL | True | None | None | [None, None] | [None, None] |
| BOTH_FAIL_06 | BASE | 93 | 9302 | MLE | 1 | RECONSTRUCTION_FAIL | RECONSTRUCTION_FAIL/RECONSTRUCTION_FAIL | True | None | None | [None, None] | [None, None] |
| BOTH_FAIL_06 | PRA | 93 | 9302 | PRA-MLE | 1 | RECONSTRUCTION_FAIL | RECONSTRUCTION_FAIL/RECONSTRUCTION_FAIL | True | None | None | [None, None] | [None, None] |
| BOTH_PASS_01 | BASE | 92 | 9201 | MLE | 1 | FULL_ENDPOINT | FULL_ENDPOINT/FULL_ENDPOINT | True | True | True | [True, True] | [True, True] |
| BOTH_PASS_01 | PRA | 92 | 9201 | PRA-MLE | 1 | FULL_ENDPOINT | FULL_ENDPOINT/FULL_ENDPOINT | True | True | True | [True, True] | [True, True] |
| BOTH_PASS_02 | BASE | 93 | 9301 | K2 | 1 | FULL_ENDPOINT | FULL_ENDPOINT/FULL_ENDPOINT | True | True | True | [True, True] | [True, True] |
| BOTH_PASS_02 | PRA | 93 | 9301 | PRA-K2 | 1 | FULL_ENDPOINT | FULL_ENDPOINT/FULL_ENDPOINT | True | True | True | [True, True] | [True, True] |
| BOTH_PASS_03 | BASE | 93 | 9302 | MLE | 1 | FULL_ENDPOINT | FULL_ENDPOINT/FULL_ENDPOINT | True | True | True | [True, True] | [True, True] |
| BOTH_PASS_03 | PRA | 93 | 9302 | PRA-MLE | 1 | FULL_ENDPOINT | FULL_ENDPOINT/FULL_ENDPOINT | True | True | True | [True, True] | [True, True] |
| BOTH_PASS_04 | BASE | 93 | 9303 | K2 | 1 | FULL_ENDPOINT | FULL_ENDPOINT/FULL_ENDPOINT | True | True | True | [True, True] | [True, True] |
| BOTH_PASS_04 | PRA | 93 | 9303 | PRA-K2 | 1 | FULL_ENDPOINT | FULL_ENDPOINT/FULL_ENDPOINT | True | True | True | [True, True] | [True, True] |
| BOTH_PASS_05 | BASE | 93 | 9303 | K2 | 1 | FULL_ENDPOINT | FULL_ENDPOINT/FULL_ENDPOINT | True | True | True | [True, True] | [True, True] |
| BOTH_PASS_05 | PRA | 93 | 9303 | PRA-K2 | 1 | FULL_ENDPOINT | FULL_ENDPOINT/FULL_ENDPOINT | True | True | True | [True, True] | [True, True] |
| BOTH_PASS_06 | BASE | 93 | 9302 | MLE | 1 | FULL_ENDPOINT | FULL_ENDPOINT/FULL_ENDPOINT | True | True | True | [True, True] | [True, True] |
| BOTH_PASS_06 | PRA | 93 | 9302 | PRA-MLE | 1 | FULL_ENDPOINT | FULL_ENDPOINT/FULL_ENDPOINT | True | True | True | [True, True] | [True, True] |
| PRA_ONLY_01 | BASE | 92 | 9201 | MLE | 2 | RECONSTRUCTION_FAIL | RECONSTRUCTION_FAIL/RECONSTRUCTION_FAIL | True | None | None | [None, None] | [None, None] |
| PRA_ONLY_01 | PRA | 92 | 9201 | PRA-MLE | 1 | FULL_ENDPOINT | FULL_ENDPOINT/FULL_ENDPOINT | True | True | True | [True, True] | [True, True] |
| PRA_ONLY_02 | BASE | 93 | 9301 | K2 | 1 | RECONSTRUCTION_FAIL | RECONSTRUCTION_FAIL/RECONSTRUCTION_FAIL | True | None | None | [None, None] | [None, None] |
| PRA_ONLY_02 | PRA | 93 | 9301 | PRA-K2 | 1 | FULL_ENDPOINT | FULL_ENDPOINT/FULL_ENDPOINT | True | True | True | [True, True] | [True, True] |
| PRA_ONLY_03 | BASE | 93 | 9302 | MLE | 2 | RECONSTRUCTION_FAIL | RECONSTRUCTION_FAIL/RECONSTRUCTION_FAIL | True | None | None | [None, None] | [None, None] |
| PRA_ONLY_03 | PRA | 93 | 9302 | PRA-MLE | 1 | FULL_ENDPOINT | FULL_ENDPOINT/FULL_ENDPOINT | True | True | True | [True, True] | [True, True] |
| PRA_ONLY_04 | BASE | 93 | 9303 | K2 | 2 | RECONSTRUCTION_FAIL | RECONSTRUCTION_FAIL/RECONSTRUCTION_FAIL | True | None | None | [None, None] | [None, None] |
| PRA_ONLY_04 | PRA | 93 | 9303 | PRA-K2 | 1 | FULL_ENDPOINT | FULL_ENDPOINT/FULL_ENDPOINT | True | True | True | [True, True] | [True, True] |
| PRA_ONLY_05 | BASE | 93 | 9301 | K2 | 2 | RECONSTRUCTION_FAIL | RECONSTRUCTION_FAIL/RECONSTRUCTION_FAIL | True | None | None | [None, None] | [None, None] |
| PRA_ONLY_05 | PRA | 93 | 9301 | PRA-K2 | 1 | FULL_ENDPOINT | FULL_ENDPOINT/FULL_ENDPOINT | True | True | True | [True, True] | [True, True] |
| PRA_ONLY_06 | BASE | 93 | 9301 | MLE | 3 | RECONSTRUCTION_FAIL | RECONSTRUCTION_FAIL/RECONSTRUCTION_FAIL | True | None | None | [None, None] | [None, None] |
| PRA_ONLY_06 | PRA | 93 | 9301 | PRA-MLE | 1 | FULL_ENDPOINT | FULL_ENDPOINT/FULL_ENDPOINT | True | True | True | [True, True] | [True, True] |

[输入冻结](../manifests/replay_roster.json) · [重复收据](P95_reconstruction_replay_results.csv) · [为何移除终态单点](../manifests/replay_energy_boundary.md)
