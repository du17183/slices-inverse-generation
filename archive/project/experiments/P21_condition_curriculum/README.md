# P21 · 连续条件编码与图闭合课程的独立 CPU 首检

**两条路线均未放行完整模型 GPU Pilot。** 条件路线保留非零带隙的局部编码及形成能的区间设计。图路线保留对 EOS 特定难度的检验，通用图难度课程当前 STOP。冻结 M1 共 9 个模型。CPU 教师强制、历史生成回溯和日程空跑分别有独立记账。

## 交付物

| 文件 | 内容 |
| --- | --- |
| [P21_condition_baseline_audit.md](reports/P21_condition_baseline_audit.md) | 原生属性输入、条件前缀及代理 |
| [P21_condition_response.md](reports/P21_condition_response.md) | 单属性三 seed、局部与远距真值区分 |
| [P21_continuous_encoding_analysis.md](reports/P21_continuous_encoding_analysis.md) | 线性、MLP、Fourier 和 RBF 合同 |
| [P21_interval_encoding_design.md](reports/P21_interval_encoding_design.md) | 区间构造覆盖与零宽一致性 |
| [P21_graph_difficulty_features.md](reports/P21_graph_difficulty_features.md) | 图字段、周期边与可见前缀 |
| [P21_length_control_analysis.md](reports/P21_length_control_analysis.md) | 分组回归、归档失败和强基线 |
| [P21_curriculum_design.md](reports/P21_curriculum_design.md) | 等更新、等 token、等样本与固定 batch 验证 |
| [P21_decision.md](reports/P21_decision.md) | 独立判定及下一阶段两项 |
| [P21_experiment_summary.csv](reports/P21_experiment_summary.csv) | 736 行指标与配对区间 |

[冻结判据](configs/preregistered.md) · [设计 SHA](configs/design.sha256) · [模型评测回执](logs/inference.log) · [历史完整性核对](logs/historical_integrity.log) · [本轮 SHA256](SHA256SUMS)

所有结构按冻结 Group ID 阅读，test 仅核验历史 SHA。未训练新的 MatterGPT，未运行生成、代理评价或 GPU。C0/C2 与历史记录未修改。A 的小数值编码只验证 CPU 合同与训练标签覆盖。B 的课程执行仅为合成日程与曝光确认。
