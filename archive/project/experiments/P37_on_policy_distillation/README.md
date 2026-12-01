# P37 C2-aware On-Policy Distillation

**STOP。** 在线蒸馏降低了学生自身 C0 前缀中的非法 Token 概率，整条请求的违例率没有可靠下降。合理唯一结构为 K4 60/128、RFT 60/128、离线 Soft KD 57/128、冻结基线 69/128。K4 对 RFT 的几何与形成能代理护栏均失败，三 Seed 正式验证、K5 与 Prefix-only 均未启动。本轮训练、生成及 GPU 诊断合计持卡 0.15982 GPU·h。

Seed 42 Pilot，用当前学生的 C0 访问状态向冻结 C2 Teacher 取证。每个实验臂、每种解码评价 128 个配对请求。K1–K4 使用同一 P17 M1 初始化，共用 200 步与 239,697 个有效监督位置。使用本项目的分阶段生成样本量规范。

| 内容 | 交付 |
| --- | --- |
| 判定与统计 | [最终判断](reports/P37_decision.md) · [生成逐臂 CSV](reports/P37_experiment_summary.csv) · [机器门禁](data/decision.json) |
| 机制前置 | [初始化](reports/P37_initialization_audit.md) · [CPU 核查](reports/P37_cpu_mechanism_audit.md) · [GKD 源码](reports/P37_gkd_source_audit.md) · [蒸馏目标](reports/P37_distillation_objective.md) |
| 真实在线证据 | [停止审计](reports/P37_on_policy_rollout_audit.md) · [概率核对](reports/P37_teacher_student_distribution.md) · [训练记录](reports/P37_training_results.md) |
| 独立验证 | [离线在线比较](reports/P37_offline_online_comparison.md) · [自身前缀](reports/P37_student_constraint_transfer.md) · [C0/C2](reports/P37_C0_C2_generation_results.md) · [多样性](reports/P37_diversity_analysis.md) |
| 成本与文献 | [等计算分析](reports/P37_equal_compute_analysis.md) · [新颖性](reports/P37_novelty_audit.md) |

[预写门和最大样本](config/gates.md) · [锁定设计](config/design.json) · [历史输入 SHA](data/source_SHA256.csv) · [逐批在线带和 SHA](runs/K4/probability_manifest.csv) · [评测端点与概率档案](runs/evaluation/) · [输出验收](data/artifact_validation.json) · [SHA256](SHA256SUMS)

在线更新完成后，写概率索引的导入错误导致第一次进程退出。实际 K4 权重和 200 批 NPZ/JSON 完整。根据已存轨迹重建索引并校验权重与监督计数后，GPU 作业继续完成尚未运行的三个对照，未重训 K4。原异常日志和计费并入总台账。[原始失败](data/online_postrun_failure.json) · [恢复凭证](data/online_postrun_recovery.json)

CPU 从 src/env.sh + preflight37.py 开始。GPU 上的 train37.py、eval_gpu37.py 要求固定 H20 UUID 且资源空闲。CPU 的 eval_cpu37.py 在独立进程使用冻结重构器。audit_online37.py 对保存的训练 NPZ 做逐位置复算。汇总依次使用 stats37.py、power37.py、reports37.py 和 verify37.py。四个 Student checkpoint 分别见 runs/K1 到 runs/K4。本轮 [冻结 Teacher 的归档副本](runs/teacher/model.pt) 与初始化数据锁记录的历史模型 SHA 一致。
