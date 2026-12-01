# P76-R 准入

**STOP · EVALUATION_BLOCKED — BSP NOT EXPERIMENTALLY TESTED**

| 固定检查 | 结果 |
|---|---|
| 结构、标签和规模 | PASS，D1 320，最终 CSE、固定 GGA/PBE、MP2020 修正及元素参考可对账。已知暴露库完整。候选内 19 条重复比较拒绝记录 |
| 覆盖、MAE | PASS，320/320，MAE 0.0909 ≤0.175 |
| 明显优于组成基线 | PASS，Ridge−ALIGNN 绝差 CI 下界 0.1320 >0 |
| 主窗口事件数及 Recall | PASS，真阳性 85，真阴性 235，Recall 83.53% ≥80% |
| 主窗口 Precision | **FAIL，71/89=79.78% <80%，差 0.2247 个百分点** |
| D3 同组成 | PASS，60 组 / 88 对，排序 CI 下界 66.10% >50% |

【已直接核查】CONDITIONAL GO 只适用于整体评价通过、同组成覆盖不足。本轮主窗口门失败。B4 轻量预测器只在 ALIGNN 已知结构暴露库不足时开放，实际 69,239 个 ID 全齐。D2 快照和次窗口保留为诊断。P0 数值已报告，既无同等级的上游逐结构暴露核查，也未被锁为主评价器。

【已直接核查】检查宿主时可见 compute-1 H20，0–3 上均有已运行负载。无资源占用或 CUDA 初始化。本轮 0 GPU·h。决定来自数值准入，未发起 GPU 任务。无新 DFT、训练、生成。

[主门合同](../manifests/locked_admission.md) · [实际窗口](../evaluators/P76R_windows.csv) · [资源](../logs/resource_ledger.csv)
