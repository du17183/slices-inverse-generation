# P27 SLICES 自监督预训练与形成能迁移

**单种子 Pilot 完成，STOP_BEFORE_FORMAL。** Seed 42 在 compute-1 GPU3 完成 1 个阶段一 epoch、四个迁移臂和一个等算力直接训练对照。共保存 560 个 C0/C2 请求及其结构结果。预训练降低等监督 token 下的验证 NLL，计入总计算后直接训练的 NLL 更低。主目标下，C2 合理唯一产出 T1 23/28、T0 27/28、T0equal 24/28。代理命中分别为 0/28、6/28、1/28。放行门未通过，未扩大到三个训练种子。Pilot 墙钟 278.092 秒，约 0.07725 GPU·h，GPU3 结束快照为 0 MiB，无运行进程。

| 交付 | 内容 |
| --- | --- |
| [初始化审计](reports/P27_initialization_audit.md) · [数据审计](reports/P27_pretraining_data_audit.md) | 原始架构、干净初始化、冻结外部数据与独立验证。 |
| [预训练](reports/P27_pretraining_results.md) · [条件微调](reports/P27_finetuning_results.md) | 真实监督 token、验证曲线、训练及配对区间。 |
| [冻结与部分解冻](reports/P27_freeze_unfreeze_comparison.md) · [等计算](reports/P27_equal_compute_analysis.md) | 同一 checkpoint、参数范围、端点及计算成本。 |
| [C0/C2 生成](reports/P27_C0_C2_generation_results.md) · [多样性](reports/P27_diversity_analysis.md) | 中央目标和两个响应探针、失败与 EOS 诊断。 |
| [最终裁决](reports/P27_decision.md) · [实验汇总 CSV](reports/P27_experiment_summary.csv) | 九项问题及全部条件/对照。 |

[运行目录](runs/42/) · [固定门槛](config/pilot.json) · [GPU 退出快照](logs/gpu_end_state.txt) · [证据复核](logs/final_verification.log) · [全产物 SHA256](SHA256SUMS)

形成能标签为可追溯数据库快照，端点形成能为冻结 OAM-L 代理口径。单种子区间仅描述该权重下的验证结构或配对采样差。原 C0 的 0 个合理结构保留入结果，首 EOS 的补充词法诊断单独报告。三处前置工程检查故障及重新核对日志保留。
