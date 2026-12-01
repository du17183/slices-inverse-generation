# P76 结构—属性双向学习

**STOP，独立标签准入未通过。** 官方 ALIGNN 形成能与带隙模型在 CPU 上各完成 2,978/2,978 次结构预测，推理计时 276.58 秒。BSP 工程测试 16/16，冻结 v4.0.2 权重在 CPU 严格加载。正式训练步数 0，新生成请求 0，GPU 占用 0 GPU·h。

| 在官方训练、验证和测试清单中均无同材料 ID | N | ALIGNN 形成能 MAE | P0 MAE | 组成 Ridge MAE | 窗口 precision / recall |
|---|---:|---:|---:|---:|---:|
| 项目 Test | 119 | 0.0446 | 0.2219 | 0.3079 | 95.8% / 100.0% |
| 外部 MP-20 同组成子集 | 1,228 | 0.0518 | 0.3570 | 0.3580 | 86.9% / 89.4% |

形成能单位 eV/atom。窗口 −1.00 ±0.35 eV/atom。都是针对档案标签的同 CIF 结果。外部清单无同 ID 的 44 组、73 对、标签差至少 0.05 eV/atom 的同组成比较中，ALIGNN 组等权排序 88.31%，95% CI [78.90%, 96.43%]。未证明不同 ID 的几何不重合。官方测试标签与外部 MP-20 同 ID 的 77 个对账样本中，15 个差值超过 0.10 eV/atom。项目没有可认证同一参考态、校正、DFT 任务和几何绑定的形成能留出面板。该数字不能作为生成模型的收益。

| 阶段 | 状态 | 主交付 |
|---|---|---|
| 文献和历史 | 完成 | [历史去重](reports/P76_historical_mechanism_audit.md) · [SPMM 和 BiSP-GP](reports/P76_related_work_and_adaptation.md) |
| P76-A | STOP | [划分与标签](reports/P76_data_and_label_audit.md) · [评价](reports/P76_independent_evaluator.md) · [同组成](reports/P76_same_composition_property_test.md) · [准入](reports/P76_A_admission_decision.md) |
| P76-B | CPU PASS | [模型与预算](reports/P76_model_and_training_protocol.md) · [泄漏回归](reports/P76_leakage_and_regression_tests.md) |
| P76-C–G | 正式臂锁定 | [训练](reports/P76_training_results.md) · [生成](reports/P76_inverse_generation_results.md) · [表征](reports/P76_condition_response_and_representation.md) |
| 裁决 | STOP | [22 个问题](reports/P76_final_decision.md) · [汇总 CSV](reports/P76_experiment_summary.csv) |

首次官方网页下载端点、第三方镜像身份校验及原训练容器的 weights_only 加载失败都留档。后续使用官方下载域并从已锁定的归档中只载入张量，保持已有环境。compute-1 当前执行上下文未映射 GPU 设备。最终科学准入依独立标签合同，即使解决 GPU 可见性也需要先补该证据。历史 C2 和历史评价原始文件未改动。

[判据封存](manifests/initial_contract.sha256) · [逐 CIF 预测](evaluators/alignn_rows.jsonl) · [执行和复算](manifests/replay.md) · [资源](logs/resource_ledger.csv) · [文件 SHA](SHA256SUMS)
