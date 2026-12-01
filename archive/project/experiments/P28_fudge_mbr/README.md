# P28 FUDGE 与 Diverse MBR

**本轮完成，FUDGE 停在单种子推理，DMBR/KMBR 停在固定池探索。** P27 有明确的首 EOS 读出错误，修复改变 C0 的结构数，等算力的停止结论仍成立。D2 GRU 的离线前缀校准通过，预先固定的 α=1 没有增加代理命中。α=0.5 有探索性信号，两个解码模式的区间下界都接触零。结构 MBR 在同池能改变选集多样性，但未稳定超过简单对照的质量—多样性权衡。CHGNet 未达目标窗门，属性驱动 MBR 不运行。

| 证据 | 文件 |
| --- | --- |
| 560 条 P27 原始 Token 对账、首 EOS 和冻结 C2 | [C0 修复报告](reports/P28_P27_C0_readout_reaudit.md) · [逐样本](p27_readout_reaudit/all_outcomes.json) |
| 形成能代理、两个简单基线、独立结构分组与校准 | [代理审计](reports/P28_property_predictor_audit.md) · [逐组](data/predictor_validation_rows.csv) |
| FUDGE 的概率校正、D2/D3、12 个生成对照与 F4 | [源码](reports/P28_fudge_source_audit.md) · [前缀判别器](reports/P28_fudge_discriminator_results.md) · [生成与重排序](reports/P28_fudge_guidance_results.md) |
| DMBR、KMBR 与同候选池选择 | [源码](reports/P28_mbr_source_audit.md) · [候选身份](reports/P28_candidate_pool_audit.md) · [选择、成本与消融](reports/P28_mbr_selection_results.md) |
| 独立的实验结论与完整汇总 | [C0/C2](reports/P28_C0_C2_comparison.md) · [算法对比](reports/P28_algorithm_comparison.md) · [裁决](reports/P28_decision.md) · [CSV](reports/P28_experiment_summary.csv) |

FUDGE 使用 compute-1 空闲 H20 GPU1，生成 192 条。推理阶段 53.399 秒，选卡和释放快照约 61.986 秒，保守 GPU 计费约 0.01722 GPU·h。GPU1 退出占用 0 MiB，无计算进程。无生成模型训练或权重更新。旧 P27 保留完整。代码审计的首次 GitHub API 403、CHGNet 旧环境与 ASE 兼容问题、无条件 CPU 解码后的 worker导入故障均有原始日志。已分别通过官方 Git 归档、进程内接口兼容、已存 token 的重构工作进程恢复。

[全部 SHA256](SHA256SUMS) · [后核查](logs/final_verification.log) · [GPU 释放](logs/fudge_gpu_end.txt) · [评价器适用范围](config/independent_evaluator_scope.md)
