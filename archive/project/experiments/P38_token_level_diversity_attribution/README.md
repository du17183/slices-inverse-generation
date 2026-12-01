# P38 结构约束解码与几何多样性

**GO_FOR_P39_PILOT。** 已完成 90 个真实前缀、442 条受控分支。P30 冻结指纹距离从 0.4512 到 0.3508，独立角度指纹从 0.3240 到 0.2185。满足 P39 门的事件：EOS。实际固定权重 GPU 用量 0.04498 GPU·h。详细判据和失败分支见下文。

对 P30 的 C0/C2 在九个冻结 checkpoint 上作历史回放，并在独立后缀随机流下对合法 Token 做受控干预。权重未更新，原 C0/C2 路径和结构重构器均复用。全部样本、概率、失败路径及源码置于本目录。

| 交付 | 路径 |
| --- | --- |
| 最终判定与总表 | [判定](reports/P38_decision.md) · [结果 CSV](reports/P38_experiment_summary.csv) |
| 历史封存、模型与事件 | [数据及权重审计](reports/P38_historical_data_audit.md) · [事件档案](reports/P38_token_event_manifest.md) |
| 概率与几何 | [同前缀概率](reports/P38_probability_space_analysis.md) · [进度和三维](reports/P38_generation_stage_attribution.md) · [组件](reports/P38_constraint_component_attribution.md) |
| 干预和研究决策 | [反事实](reports/P38_counterfactual_intervention.md) · [采样准入](reports/P38_adaptive_sampling_proposal.md) · [文献定位](reports/P38_novelty_analysis.md) |
| 可复算件 | [历史事件](data/events) · [回放 NPZ](runs/replay) · [新分支和结构](runs/intervention) · [逐分支 CSV](data/counterfactual_per_branch.csv) · [验收](data/validation.json) · [SHA256](SHA256SUMS) |

使用 `source src/env.sh`。顺序由 `audit38.py`、`geometry38.py`、`launch_gpu.sh replay`、`metrics38.py`、`stages38.py`、`launch_gpu.sh intervention`、`reconstruct38.py`、`causality38.py`、`reports38.py`、`verify38.py` 构成。GPU 入口要求 compute-1 卡 3 的冻结 UUID 和空闲检查，重构 CPU 入口需显式清空 CUDA_VISIBLE_DEVICES。同权重、原条件、原分词及后端均锁定。

[预写分析规则](config/prereg.md) · [预写 SHA](config/prereg_SHA256) · [选择和阶段表 SHA](config/intervention_selection_SHA256) · [资源日志](logs)
