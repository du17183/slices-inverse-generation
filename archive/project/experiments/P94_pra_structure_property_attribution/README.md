# P94 · PRA 结构收益与属性控制归因

**STOP，P95 准入 0 项。** PRA 的可复验收益主要来自原生图通过后的 CIF 成功率。PRA-MLE 相对 MLE 有 54 个额外 CIF、52 个额外合理唯一结构。PRA-K2 相对 K2 有 45 个额外 CIF、48 个额外合理唯一结构。较大的库外结构池带动 ALIGNN 联合产出，库外类条件命中比例略降。

同权重指针关闭和可见键逆序表明已学检索有作用，但原融合的端点真值概率平均低于关闭时。K2 提高固定教师前缀的属性置换敏感性。两个代理的自由生成变化随 Seed，PRA 与 K2 的联合产出交互不稳定。保存 PRA 为结构增强消融，K2 为训练强基线。

本轮消耗 **0 GPU·h**。复用了 P92 的 2,100 条与 P93 的 6,000 条完整请求记录。18 个权重文件按 SHA 认证。P92、P93 分开使用，CIF、评分阈值和既有配置保留原口径。审计过程中修复了 CPU 导入路径和看门狗缺失计时汇总。历史样本和失败状态保持原身份。

## 导航

- [最终决策、六张表与 20 问](reports/P94_final_decision.md) · [P95 候选逐项裁决](reports/P94_next_algorithm_recommendation.md)
- [完整性](reports/P94_data_integrity_audit.md) · [生成漏斗](reports/P94_generation_funnel_analysis.md) · [结构、组成与拓扑](reports/P94_structural_diversity_attribution.md)
- [指针与引用距离](reports/P94_pointer_mechanism_analysis.md) · [属性控制与代理分歧](reports/P94_property_control_attribution.md)
- [2×2 因子效应](reports/P94_factorial_effects_reanalysis.md) · [开销](reports/P94_compute_cost_attribution.md)
- [逐请求](reports/P94_recomputed_per_request_results.csv) · [失败](reports/P94_failure_attribution.csv) · [结构分层](reports/P94_structure_stratification.csv) · [指针分层](reports/P94_pointer_distance_results.csv) · [代理分歧](reports/P94_proxy_disagreement.csv)
- [分析合同](manifests/analysis_protocol.md) · [输入 SHA](manifests/input_sha256.csv) · [交付核验](manifests/verification.json) · [输出 SHA](SHA256SUMS)

## CPU 复算入口

```bash
source src/cpu_env.sh
"$P94_PY" src/integrity.py
"$P94_PY" src/structure.py
"$P94_PY" src/pointer.py
"$P94_PY" src/analysis94.py
"$P94_PY" src/report94.py
"$P94_PY" src/verify94.py
```
