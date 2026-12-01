# P54 增量周期图关系预测

**STOP。P55 GPU Pilot 不放行。** 在第 4、6、8、10 条完整边后，图拓扑相对度数及已见节点对等强控制的宏 AP 增量分别为 +0.0052、+0.0059、+0.0011、+0.0022，四项均未通过预写门。第 8 条边以较弱对照比较仍有约 +0.135 的增量，加入度数及节点对的历史边数后，这部分差距大多缩小。具体周期标签在三个位置有小幅探索性改善，R3 未可靠超过独立边际。旧早期严格覆盖 2.59%，规范化的旧事件诊断提高到 4.80%，仍低于 15%。

本轮在 compute-2 使用 CPU。0 GPU·h，无 Transformer 前向、训练、新结构生成、SLI2Cry 或 DFT。保留原 P53 和三 Seed K=2 的冻结判定。P54 未确立第二核心算法。

## 报告与产物

- [最终判定及 20 问索引](reports/P54_decision.md) · [准入规则](reports/P54_preregistered_gpu_gate.md) · [试验汇总](reports/P54_experiment_summary.csv)
- [P53 复现](reports/P54_P53_reproduction.md) · [输入完整性](reports/P54_input_integrity_audit.md) · [P53 源输入哈希](p53_copy/data/input_sha256.json)
- [四阶段指标](reports/P54_incremental_relation_stage_analysis.md) · [指标 CSV](reports/P54_incremental_relation_stage_summary.csv) · [强控制检验及跨视图预测](reports/P54_independent_information_analysis.md)
- [早期覆盖](reports/P54_early_prefix_coverage.md) · [周期规范化对齐](reports/P54_canonical_prefix_matching.md) · [逐视图证据](data/alignment_rows.jsonl.gz)
- [增量关系目标](reports/P54_incremental_relation_objective.md) · [候选空间](reports/P54_relation_candidate_space.md) · [损失对照](reports/P54_relation_loss_comparison.md) · [最小网络合同](reports/P54_minimal_architecture.md)
- [因果审计](reports/P54_causal_audit.md) · [标签隔离](reports/P54_label_input_separation.md) · [历史机制区别](reports/P54_P35_mechanism_difference.md) · [文献定位](reports/P54_novelty_audit.md)

前缀、目标、原图和映射分别见 [前缀状态](data/prefix_states.jsonl.gz)、[未来多重关系标签](data/future_targets.jsonl.gz)、[冻结图和映射副本](p53_copy/data/graphs_and_witnesses.jsonl.gz)。逐样本阶段覆盖在 [阶段清单](data/stage_manifest.csv)。四阶段各有统计 JSON、晶体索引 JSON 和逐候选预测 NPZ，文件名为 `data/stage_{4,6,8,10}_{results.json,val_groups.json,predictions.npz}`。每个 NPZ 中 pair 的行序由同阶段的 val_groups JSON 索引。typed 维度依 `src/prefix54.py` 定义的原生 27 电压顺序，自环只评有效 13 维，其他列为未启用位置。分组 CV、统计种子及校准分箱存于各阶段 JSON。主终点重抽样和符号置换分布单独保存于 [NPZ](data/crystal_resampling_primary.npz)。P53 路径原件、失败日志及歧义记录保留于 [复现记录](reports/P54_P53_reproduction.md) 和 [封存核对](data/verification.json)。

在 P54 目录执行 `bash src/replay.sh` 复跑三个 P53 脚本，然后 `source p53_copy/src/env.sh`。依次使用环境 Python 运行 `src/reproduce54.py`、`src/prefix54.py`、`src/contracts54.py`、`src/probe54.py 4`、`src/probe54.py 6`、`src/probe54.py 8`、`src/probe54.py 10`、`src/report54.py`、`src/verify54.py`。脚本写入 P54 本目录，读到的历史文件不变。

[原始任务](data/protocol.md) · [预检日志](logs/preflight.log) · [预注册 SHA256](data/preregistered.sha256) · [完整 SHA256](SHA256SUMS)
