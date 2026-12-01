# P55 标准 K=2 MTP 约束介入归因

项目在 compute-2 上使用 CPU 做冻结前向及分析。原始输入、掩码、实验权重与历史终点只读。没有增加训练、生成、重构或 DFT。GPU 用量 0 GPU·h。

**STOP。P56 不放行。** 三 Seed 在原始高压分层上的额外 H1 收益为 +0.1262、+0.1482、+0.1477 nat/token。控制目标角色和语法阶段后各区间均跨零；加完整控制后为 −0.3181、−0.3344、−0.3340。H2 与 H1 的调整后关联、真实 C2 轨迹的跨臂一致性均未通过。P46 原 C2 合理唯一率 +9.67 pp 的局部证据与 INCONCLUSIVE 判定保留。

从 15:09 左右开始到 15:19:45（北京时间），恢复前向及写入 logits 约 10 分 40 秒墙钟，涵盖共享起点与三 Seed 双臂。共归档 29 个 FP32 logits 文件，4,185,106,840 字节。三 Seed 按独立 CPU 分段并行，不能用分段累加估计墙钟。之后继续写分析脚本并处理一次 NumPy 文件头解析错误。只修正了新文件的形状元数据，留存原头和数据段 SHA，前向未重跑。逐位置概率重放约 1 分 35 秒；模型大小、位置规模及分段时见下列日志。没有 GPU 排队或读取耗时归因。

## 报告

- [最终判定与二十问索引](reports/P55_decision.md) · [预注册](reports/P55_preregistered_analysis.md) · [实验汇总](reports/P55_experiment_summary.csv)
- [Checkpoint 审计](reports/P55_historical_checkpoint_audit.md) · [历史覆盖](reports/P55_position_data_coverage.md) · [输入完整性](reports/P55_input_integrity.md)
- [实际约束介入定义](reports/P55_constraint_activation_definition.md) · [压力及 Top1/Top-p](reports/P55_constraint_activation_statistics.md) · [规则类型](reports/P55_constraint_type_attribution.md)
- [位置收益](reports/P55_positionwise_mtp_benefit.md) · [H2 结果](reports/P55_h2_auxiliary_analysis.md) · [协变量拆分](reports/P55_confounding_analysis.md) · [匹配](reports/P55_matched_position_analysis.md) · [回归](reports/P55_constraint_interaction_model.md)
- [轨迹口径和结果](reports/P55_rollout_constraint_analysis.md) · [反事实](reports/P55_counterfactual_mask_analysis.md) · [请求相关性](reports/P55_sequence_level_analysis.md) · [冻结生成归因](reports/P55_generation_benefit_attribution.md)
- [算法假设](reports/P55_algorithm_hypotheses.md) · [机器可读判定](data/decision.json) · [完整性校验](data/verification.json)

## 逐位置数据

每个真实序列和历史请求用 `data/{A_train,A_val,rollout_42,rollout_43,rollout_44}_manifest.jsonl.gz` 定位，生成请求保留历史 415 Token 及首 EOS 截断。对应 `data/*_masks.npz` 用 `offsets` 定位平铺位置，`legal` 低位优先 packbits，宽度 183。语法、合法集合、覆盖、角色、目标和成分字段见同名 `*_mask_audit.json`。两种模型在相同前缀上共享这个输入和合法 mask。按 Seed 保存 `data/*_H1_logits.npy`、`data/*_H2_logits.npy`，索引同掩码。H2 仅在 MTP 模型有真实头。参考 M0 仅用于共享起点压力/熵。 `data/metrics_*.npz` 保存位置 NLL、概率压力、候选删减、TV、规则质量、历史决策在两分布下的概率。 `data/teacher_*.json`、`matches_*.jsonl.gz`、`crystal_bootstrap_seed_*.npz` 分别保存分层/回归、逐匹配对与重抽样。 `data/request_metrics_*.jsonl.gz` 与 `archived_first_divergence_*.jsonl.gz` 保存历史结构终点对照。

P55 自己输出的 NumPy 文件头修复及 payload SHA 独立保存于 [修复证据](data/npy_header_repair.json)。该修复只改变形状的序列化文本，模型输出的 FP32 二进制值逐文件核验一致。

复算时先 source src/env.sh。在新输出副本运行 prepare55.py、masks55.py（A_train、A_val、rollout_42、rollout_43、rollout_44），forward55.py（M0、42、43、44），逐 Seed 运行 metrics55.py、stat55.py、roll55.py。再运行 sensitivity55.py、roll55.py pooled、report55.py、verify55.py。新的 forward 已以原生整数写标准形状。预注册固定种子、模型及统计配置保留。

[分段时间 Seed42](data/forward_42.json) · [Seed43](data/forward_43.json) · [Seed44](data/forward_44.json) · [预注册 SHA](data/prereg.sha256) · [输入哈希](data/input_sha256.json) · [交付 SHA256](SHA256SUMS) · [GPU 账本](data/gpu_usage.json)
