# 请求、重建与端点的关联审计

**第一道门 PASS。** 5,200 条保存原始 SLICES 的请求均能用真实 ID 与各自生成记录对账。3,832 条完整端点请求全部关联到可读 Stage 3 CIF，组成与 SLICES 一致。每行保留原臂、目标、批种子、检查点和原始字符串。 [逐请求映射](Request_Endpoint_Mapping.csv) · [数据质量](Request_Data_Quality.csv) · [原文件 SHA](audit/mapping_inputs.sha256)

| 核查项 | Legacy | P1.6-C | P1.7-A | 合计 |
|---|---:|---:|---:|---:|
| 保存原始 SLICES | 1,000 | 1,200 | 3,000 | 5,200 |
| 完整且 CIF 可读，组成一致 | 373 | 719 | 2,740 | 3,832 |
| 有后验形成能代理 | 373 | 719 | 2,740 | 3,832 |
| 有形成能与带隙双代理 | 373 | 0 | 0 | 373 |
| 有独立真实性质标签 | 0 | 0 | 0 | 0 |

【已直接核查】4,917 条通过电压图严格解析。其余 283 条保留在分母。5,200 个原始 Request ID 唯一，0 条请求有多个最终 CIF。3,907 条请求保存多个阶段文件，含中间结果和部分失败。 [分队列](audit/mapping_summary.json) · [阶段路径](audit/request_stage_paths.csv) · [解析失败](audit/failed_checks.csv)

【已直接核查】3,832 条终态请求关联 2,449 个不同路径和 2,425 个不同 CIF SHA256。1,339 个路径被多个请求引用，涉及 2,722 条请求。按文件字节计，1,346 个内容被多个请求引用，涉及 2,753 条请求。相同 CIF SHA 全部位于同一 E2 类。容差结构匹配在 E2 内执行。 [反向索引](audit/endpoint_reverse_index.csv) · [E3 对照](equivalence/E3_within_E2_pairs.csv)

【已直接核查】Legacy 以 SP 开头的候选 ID 查到生成与解码日志。P1.6/P1.7 以原串 SHA256 前 20 位为解码工作 ID，逐条核对工作输入、收据状态和终态路径。P1.7 的 12 个收据与 P1.6-B/C 的封存收据逐字段相等，其中 6 个来自此次请求范围之外的 P1.6-B。3,910 条请求有解码壁钟，关联 2,502 个物理工作项，其中 2,496 个最初由本次覆盖的三个池产生。 [P1.6 解码关联](../../slices_baseline_diagnostic_20261120/p16_20261120/src/evaluate_phase.py#L64) · [P1.7 复用](../../slices_baseline_diagnostic_20261120/p17_20261120/src/evaluate_reserve.py#L26) · [成本](replay/physical_stage_costs.csv)

【已直接核查】底层收据中 3,294 条终态记录收敛，538 条记录未收敛。62 条终态在各自历史参考库中有结构匹配，3,770 条在各自口径下无匹配。Legacy 比附带数据，另两队列比训练参考，不能合成统一新颖率。 [逐件](Request_Endpoint_Mapping.csv)
