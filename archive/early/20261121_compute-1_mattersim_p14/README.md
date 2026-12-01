# P14 MatterSim 分层配对评价

**STOP。MatterSim 1M 固定晶胞 56/64，联合 53/64。5M 联合 47/64，OAM-S 联合 55/64。**

各阶段通过数均以固定分母 64 报告。64 个独立组来自 3,832 条历史端点，覆盖 60 个化学体系、57 种元素、2–20 原子。抽样配比为 16／16／12／8／8／4。

- 1M 全流程 P95 为 16.91 秒，联合单阶段 P95 为 8.03 秒。正式两势及原生 batch GPU 3 实测作业墙钟合计约 17.47 分钟。
- 1M 联合失败在高、低分歧组分别为 6/16、1/16。
- 3,832 请求的 1M 工程成本估计 7.31 [5.66, 9.05] GPU·h。预估无新任务被启动。
- P12 同状态 PBE E/F/S 对照 9/9。ALIGNN 预测覆盖 input／1M／5M 为 64/62/62，合格联合终态的代理敏感性单列。

本轮不新增 DFT、不生成或训练。GPU 4 无 P14 CUDA 上下文。MatterSim 总能量为预筛数值，ALIGNN 为带隙代理。失败结构和过程日志完整保留。

## 结果入口

- [抽样与历史映射](sampling/P14_Sampling_Report.md) · [源文件和哈希核验](audit/hash_verification.json)
- [1M](reports/P14_MatterSim_1M_Report.md) · [5M](reports/P14_MatterSim_5M_Report.md) · [OAM-S](reports/P14_NequiP_Report.md)
- [几何与异常](reports/P14_Geometry_Report.md) · [模型分歧](reports/P14_Disagreement_Report.md) · [PBE 与 ALIGNN](reports/P14_PBE_ALIGNN_Report.md)
- [计时、批吞吐和预测](reports/P14_Performance_Report.md) · [扩展门](reports/P14_GO_STOP_Decision.md) · [后续计划](reports/P14_Expansion_Plan.md)
- [输出文件 SHA256](SHA256SUMS)
