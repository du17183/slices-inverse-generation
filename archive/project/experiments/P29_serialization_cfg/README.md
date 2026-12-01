# P29 SLICES 等价视图增强与 MatterGPT CFG

**随机等价序列增强 CONDITIONAL GO，证据限于替代序列鲁棒性。形成能 CFG STOP。均未放行三训练种子或联合训练。**

Seed 42 的六个对照训练 463 步，各用相同 1,604,730 个有效监督 token。完成 192 个序列增强和 288 个 CFG 生成请求，全部评估并保存失败。C0 与 P16 C2 同用 P28 首 EOS 读出。compute-1 H20 GPU1 的 Python 实验计时 297.86 s（0.08274 GPU·h），进程已退出。

| 交付 | 文件 |
| --- | --- |
| EOS 读出 | [重放核查](reports/P29_eos_readout_audit.md) |
| 数据门 | [等价视图审计](reports/P29_equivalent_view_audit.md) |
| 序列增强 | [实现](reports/P29_serialization_implementation.md) · [Pilot](reports/P29_serialization_pilot.md) |
| CFG | [上游和模型接口](reports/P29_cfg_source_audit.md) · [Null 合同](reports/P29_null_condition_audit.md) · [Pilot](reports/P29_cfg_pilot.md) |
| C0/C2 结果 | [主表和置信区间](reports/P29_C0_C2_generation_results.md) · [机器表](reports/P29_experiment_summary.csv) |
| 质量、速度 | [多样性与新颖性](reports/P29_diversity_analysis.md) · [GPU 与 CPU 成本](reports/P29_throughput_analysis.md) |
| 结论 | [最终决策](reports/P29_decision.md) |
| 证据 | [原始请求、模型、结构和逐样本记录](runs/42) · [CPU 和 GPU 审计](logs) · [实验前冻结清单](config/gpu_inputs.sha256) · [总校验](SHA256SUMS) |

语料为 P26/P27 已追踪的 MP-20 冻结快照训练/验证分组。官方 Alex-20 完整归档不参与。物性命中按冻结 P0 形成能代理解释。训练组风险、所有拒收视图和算力口径的证据见各报告。外部 CrystalFormer 原始代码的固定版本见来源审计。运行缓存和临时文件位于 runtime，内容可重建。
