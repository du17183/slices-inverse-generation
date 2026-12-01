# MatterGPT P9 多性质候选搜索

**CONDITIONAL GO，保留基本性质排序作离线基线。** 固定测试池支持在相同查询数下富集成对性质命中。复杂策略没有稳定超过简单排序，暂无依据启动统一 MatterGPT 重训或将 P9 立为独立算法创新点。 [完整判定](reports/P9_GO_STOP_Decision.md)

| 问题 | CPU 实测 |
|---|---|
| 数据与泄漏 | 固定 1903/238/238；无精确重复和常规跨折结构匹配，发现 3 个 Train↔Test 宽松近重复。主分析原样保留 Test。逐条 DFT 计算签名未核查 |
| 两个性质 | 形成能 MAE 0.1265 eV/atom、Spearman 0.983；带隙 MAE 0.4552 eV、Spearman 0.740；正带隙 MAE 0.8492 eV |
| 不确定性 | Bootstrap 风险与误差 Spearman 0.395 / 0.814；名义 90% 覆盖实测 94.54% / 85.71%；作为风险提示有价值 |
| 同一 238 件池、每目标取 16 | 随机 0.44、A1 简单排序 2.50、双窗 PoI 3.25、Pareto 2.25、qEI 2.00 个平均双命中。主预设增益门槛为相对 A1 至少多 1 个 |
| 选择偏差 | A1 的 29 次预测双命中中，6 次得到标签支持。历史生成件上目标距离的跨代理相关为 0.036–0.589 |
| 重建与新颖性 | 5,200 行历史请求保留，分开报告 373 / 719 / 2740 个完整端点。没有可用的生成件独立双性质真值加稳定性，端到端合格率与成本尚不能计算 |
| 基座 | P3 未训练。P1.5/P1.6 已有四份固定划分的本地 183/415 双目标模型，CPU strict load 均通过 |
| 资源 | 0 GPU、0 新 MatterGPT 前向/生成/训练、0 DFT、0 新 SLI2Cry。允许的 CPU 小模型拟合与评价约 30.68 秒，排序任务约 2.1 秒 |

表中实验量为【已直接核查】。论文定位、外推和 GO 判定为【由数据推断】。固定库标签和历史生成件旧代理分开保留。P0–P8 归档 SHA256 首末核对记录见审计目录。

## 入口

- 数据、标签、结构泄漏与模型 [数据](audit/Dataset_Audit.md) · [标签](audit/Property_Label_Audit.md) · [泄漏](audit/Leakage_Audit.md) · [模型](audit/Model_Audit.md)
- CPU 模型 [模型与排序](reports/P9_Predictor_Report.md) · [校准、OOD、代理投机](reports/P9_Uncertainty_Report.md) · [逐结构预测](predictors/heldout_predictions.csv)
- 候选政策 [搜索报告](reports/P9_Search_Report.md) · [逐目标结果](candidate_search/ranking_results.csv) · [逐选中](candidate_search/selection_records.csv) · [预算](candidate_search/budget_comparison.csv) · [Pareto PDF](candidate_search/pareto_front.pdf)
- 真实生成旧档案 [重建统计](reconstruction/Reconstruction_Audit.md) · [逐请求](reconstruction/available_reconstruction_records.csv) · [代理一致性](reconstruction/generated_proxy_agreement.csv)
- 方法定位 [文献查重](literature/novelty_audit.md) · [创新性](reports/P9_Novelty_Report.md) · [一项待证假设](reports/P9_Algorithm_Proposal.md)
- 封存 [预设分析](prereg.md) · [预设 SHA](prereg.sha256) · [输入](audit/INPUTS_SHA256SUMS) · [完整 SHA](FILES_SHA256SUMS)

## 复核与复跑

用于拟合的文件及归档源见 `audit/INPUTS_SHA256SUMS`。在本目录 `sha256sum -c FILES_SHA256SUMS` 可核验交付。用新目录复跑，复制 prereg、`src/` 和 `audit/input_paths.json`。创建 `audit/`、`predictors/`、`candidate_search/`、`reconstruction/` 输出子目录。示例使用原机上的 CPU 解释器和已存在依赖，无需安装。

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
P9_PY=@WORKSPACE@/alm/.venv/bin/python
"$P9_PY" src/data_audit.py
"$P9_PY" src/predictors.py
"$P9_PY" src/search.py
"$P9_PY" src/supplement.py
P9_DEPS=@DIAGNOSTIC_ROOT@/runtime/deps
PYTHONPATH="$P9_DEPS" "$P9_PY" src/archive_audit.py
"$P9_PY" src/generated_proxy.py
```

图表由 `src/plot_pareto.py` 读取留出标签/预测前沿表生成。PNG 为 450 dpi 预览，SVG/PDF 为独立矢量输出。对数仅作用于非负距离加 1 与常数 2。日志中的 TIFF 与分辨率提示仅涉及预览格式，PDF 文本和碰撞检查通过。
