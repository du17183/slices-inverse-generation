# P103 · SLICES 等价表示与自回归一致性

**STOP，进入 P104 的候选为 0。本轮实际 GPU 开销 0 GPU·h。**

- 【已直接核查】1,734 个历史训练结构组包含 6,904 个合格替代序列。另有 884 个验证替代序列。11 个同图却几何互配失败的视图对已复验，继续隔离。
- 【已直接核查】同一冻结 MatterGPT 的 238 对等长、等 Token 频次样本，重排边事件使教师强制 NLL 从 1.0331 升到 3.6917 nats/token，差 +2.6586，95% 结构区间 [2.5441,2.7679]。
- 【已直接核查】13,500 条 P93/P101 既有自由生成轨迹回放。可识别语法、EOS、图和后端阶段；所需的合法动作误差传播因果证据与四个模型的跨视图局部预测存档均缺失。
- 【由数据推断】P29 随机视图、P63 标准边际化和 P37 在线蒸馏的既有反例，阻止把这些训练目标作为新的第二核心算法提交。旧 P101/P102 STOP 和既有 C2、K2、PRA、数据与权重合同继续生效。

| 交付 | 位置 |
|---|---|
| 预先写定的 CPU 口径和用户原协议 | [分析协议](reports/P103_analysis_protocol.md)、[SHA256](manifests/prereg.sha256)、[用户文本](manifests/user_protocol.md) |
| 等价定义、变换和数据 | [定义](reports/P103_equivalence_definition.md)、[变换](reports/P103_equivalence_transformation_catalog.md)、[数据审计](reports/P103_equivalent_dataset_audit.md) |
| 三个核心清单 | [视图](manifests/P103_equivalent_view_manifest.csv)、[结构](manifests/P103_structure_identity_manifest.csv)、[数据划分](manifests/P103_data_split_manifest.csv) |
| 预测与训练监督 | [NLL / 表示](reports/P103_equivalence_sensitivity.md)、[Rollout](reports/P103_rollout_aware_analysis.md)、[监督和泄漏](reports/P103_supervision_and_leakage_audit.md) |
| 算法与对照 | [四个等价目标](reports/P103_equivalence_aware_algorithm_design.md)、[组合](reports/P103_combination_feasibility.md)、[C2/K2/PRA 独立性](reports/P103_c2_k2_pra_independence.md) |
| 文献与判定 | [44 篇文献](reports/P103_literature_review.md)、[准入排序](reports/P103_next_algorithm_recommendation.md)、[五张表与二十问](reports/P103_final_decision.md) |
| 完整性与资源 | [源文件证据](manifests/P103_historical_source_sha256.csv)、[检查点完整性](manifests/P103_checkpoint_provenance.csv)、[源码身份](manifests/P103_source_identity.json)、[闭合检查](manifests/P103_final_verification.json)、[资源](manifests/P103_CPU_resource_ledger.json)、[全部 SHA256](SHA256SUMS) |

复核可在本目录的既有 Python 环境下运行。等价见证、敏感性复算、轨迹回放和诊断只用 CPU。脚本输出写入本目录，运行前可备份已有新产物或复制目录另行复算。

```bash
sha256sum -c SHA256SUMS
source src/env.sh
"$PY103" src/verify_archive.py
```
