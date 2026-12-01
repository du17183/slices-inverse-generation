# SLICES 材料逆向生成基线

**v4.0.2 工程基线 9/9 完成。原论文完整复现 BLOCKED。** 项目保存在 dxl，使用 compute-1 物理 3、4 卡，使用隔离开发环境与已校验的公开解码、代理权重。

- 代码锁定了四个原 Git 仓库与一个 v4.0.2 独立快照。MatterGPT 与 MatGPT 使用不同的条件注入和权重接口。
- 源快照恢复 2,383 个 CIF，复核后固定 1,903／238／238 的开发划分。公开带隙文件有 280,033 行，记录缺口见数据报告。
- 训练与评价按三个种子和三个条件任务记录。当前只保留创新接口形状，开关关闭。

| 交付 | 路径 |
| --- | --- |
| 源码审计 | [code_audit.md](reports/code_audit.md) |
| 运行环境 | [environment_report.md](reports/environment_report.md) |
| 数据与防泄漏 | [dataset_audit.md](reports/dataset_audit.md) |
| 实测基线 | [baseline_report.md](reports/baseline_report.md) |
| 实验总表 | [experiment_summary.csv](reports/experiment_summary.csv) |
| 后续计划 | [next_stage_plan.md](reports/next_stage_plan.md) |
| 文件身份 | [SHA256SUMS](SHA256SUMS) |

[结构请求与模型身份复核](reports/integrity_receipt.json) · [四仓库版本和检出日期](reports/source_versions.csv) · [原生图拒绝日志](reports/graph_reject_audit.csv)
