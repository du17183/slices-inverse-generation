# MatterGPT P10 周期图等价类与多保真验证

**映射与等价判定 PASS，PGE-MFV 加速研究 STOP。** 原串缓存已覆盖大部分重复工作。E2 额外可免除的全部历史工作项只占 **0.107%**，且这仍需假设可以安全跳过整条工作。已跑划分中的类轮转没有增加可比较的代理合格产出。

| 里程碑 | 本轮结果 |
|---|---|
| 请求关联 | 5,200 条原请求，4,917 条可解析周期图，3,832 条完整可读 CIF，0 重复请求 ID |
| 实际端点 | 2,449 个文件路径、2,425 个 CIF 字节键，2,418 个 E2 内几何簇 |
| 三层等价 | E1 3,485 类、E2 3,474 类。12 个 E2 类含不同原始字符串；7 个有独立的异字节终态对，几何 7/7 匹配 |
| CPU 测试 | 704 个有预期的双向检查全部通过，另验证封顶 UNKNOWN 与 E2 相同但 E3 不匹配的反例 |
| 成本与回放 | 2,502 个物理验证收据，1,408 次请求引用已复用。同队列 E2 比原串缓存的理论最多减 13.49 秒，0.107%。Legacy 四个预算截点代理合格数维持 3、6、11、32 |
| 物性证据 | 3,832 条的形成能来自 MLIP，373 条还有旧带隙代理，独立真实性质标签为 0 |
| 运行边界 | CPU 读取、图算法和几何匹配。GPU、MatterGPT 训练或生成、新 SLI2Cry、MLIP 与 DFT 次数均为 0 |

表中数字为【已直接核查】。STOP 为【由数据推断】。本轮以收到的 P10 正文为准，末尾的负例条目在“仅周期秩相同但”处截断，按已明确的要求完成同秩非等价测试与回放。

## 交付入口

- 请求与端点 [关联报告](Reconstruction_Endpoint_Audit.md) · [逐请求映射](Request_Endpoint_Mapping.csv) · [含 E1–E3 的完整映射](equivalence/request_endpoint_classes.csv) · [数据状态](Request_Data_Quality.csv) · [缺失报告](Missing_Data_Report.md)
- 三层算法 [数学合同](equivalence/Three_Level_Contract.md) · [实现](src/voltage_graph.py) · [CPU 测试](equivalence/correctness_summary.json) · [E3 对照](equivalence/E3_within_E2_pairs.csv)
- 成果裁决 [成本与最终决定](reports/P10_Cost_and_Decision.md) · [等预算回放](replay/EqualBudget_Replay.csv) · [重建阶段计费](replay/cost_attribution.csv)
- 复核 [预设规则](prereg.md) · [预设 SHA](prereg.sha256) · [P9 前核查](audit/p9_before.sha256) · [P9 后核查](audit/p9_after.sha256) · [输入与 CIF SHA](audit/mapping_inputs.sha256) · [本次交付 SHA](FILES_SHA256SUMS)

## 重跑

先复制到新目录或清楚标记为新输出版本。运行时需要既有 P9、SLICES v4.0.2 与本项目 Python 依赖。执行环境由 src/env.sh 设为 CPU。顺序为 audit_mapping.py、test_voltage_graph.py、classify.py、check_geometric_counterexample.py、replay_costs.py。各源码结果可由校验脚本 verify_delivery.py 核对。旧归档使用 P9 的原 HASH 清单检查。
