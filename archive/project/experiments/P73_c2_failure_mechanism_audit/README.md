# P73 C2 剩余失败机制审计

**结论。缺 EOS 的 34 条源于可证明的窗口终止缺口。剩余失败主要发生在已通过原生图检查之后。通用 FFAD 不作为 P74 主线。下一步优先 CPU 图—重构接口验证。**

C2 1,500 请求，1,247 合理，1,237 合理唯一，253 失败。34 条窗口耗尽，44 条原生图拒绝，160 条重构异常，11 条精修塌缩，3 条几何过滤，1 条 CPU 看门狗。145 个原生检查通过的断连商图全部重构失败。其中 142 个有维度差 c−1 的原始异常。

本轮仅 compute-1 CPU，0 GPU·h。既存 CIF 已读和逐文件核验。没有生成、训练、重构、几何优化或 DFT。1,500 对原输入及 P71/P72 历史 SHA 均核对。

- 表一 [C2 完整首停漏斗](reports/P73_failure_funnel.md)
- 表二 [C0/C2 配对结果](reports/P73_C0_C2_paired_comparison.md)
- 表三 [253 个未通过请求](reports/P73_failure_taxonomy.md)
- 表四 [未来可行性和 CPU 成本](reports/P73_cpu_verifier_results.md)
- 表五 [下一算法准入](reports/P73_candidate_algorithm_ranking.md)

[25 项回答](reports/P73_final_decision.md) · [主结果 CSV](reports/P73_experiment_summary.csv) · [逐请求 CSV](reports/P73_per_request_failure_attribution.csv) · [源码身份](source_audit/source_lock.json) · [SHA256](SHA256SUMS)
