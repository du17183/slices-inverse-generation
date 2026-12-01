# P22 · 局部 RBF 与节点数控制的 EOS 难度

**RBF STOP，目标区间延后，离线 EOS 难度排序 GO，EOS 课程 CONDITIONAL GO。** 本轮在 CPU 上完成九组冻结主干残差适配与三个 M0 历史基线的同网格前向，独立完成三个联合 M1 的 EOS 审计、规模控制与等曝光课程日程验证。实际工作使用冻结的数据划分与权重。

## 完整交付

| 文件 | 内容 |
| --- | --- |
| [P22_condition_encoder_audit.md](reports/P22_condition_encoder_audit.md) | 条件链、单属性权重、零/非零数据定义 |
| [P22_rbf_residual_design.md](reports/P22_rbf_residual_design.md) | 4/8 中心与残差模型数学及 CPU 合同 |
| [P22_rbf_parameter_matched_comparison.md](reports/P22_rbf_parameter_matched_comparison.md) | 三种子 CPU 残差对照与预算 |
| [P22_bandgap_local_response.md](reports/P22_bandgap_local_response.md) | ±0.175 eV 主分析、远距和零带隙护栏 |
| [P22_eos_difficulty_analysis.md](reports/P22_eos_difficulty_analysis.md) | EOS NLL、Margin、概率、Brier 和三层阶段口径 |
| [P22_node_count_control.md](reports/P22_node_count_control.md) | E0–E3、节点层、组级区间及加强基线 |
| [P22_seed_stability.md](reports/P22_seed_stability.md) | 跨种子秩、困难组重合和匹配课程 |
| [P22_decision.md](reports/P22_decision.md) | 研究去留与后续验证 |
| [P22_experiment_summary.csv](reports/P22_experiment_summary.csv) | 1,271 行逐指标与区间，探索性加强控制另见 JSON |

[预注册](configs/preregistered.md) · [设计 SHA](configs/design.sha256) · [工程门](data/adapter_cpu_gate.json) · [核验日志](logs/verification.log) · [文件 SHA256](SHA256SUMS)

测试集仅核查旧 SHA。真实模型始终在 CPU 上，新增训练仅作用于条件残差。课程训练、生成、性质代理与 DFT 均未执行，历史 C0/C2、数据、报告与权重不变。下游收益需要单独实验。
