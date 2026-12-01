# P50｜SLICES 的未来 token 训练监督

本阶段按 TOP、MuToR、LightMTP 逐个做作者源码核查、CPU 门、Seed 42 Pilot 和决策。只使用 compute-2 GPU 0，允许与原有任务共享。共同基线为 M0 冻结模型、M1 同曝光 MLE、M2 标准 Parallel K=2、M5 P48 W3。固定 C0/C2，保留解析、重构和代理预测失败的请求。

- [项目与数据审计](reports/P50_project_audit.md)
- [GPU 资源审计](reports/P50_compute_resource_audit.md)
- [Pilot 判据](config/pilot_gate.md)
- [TOP 作者源码](TOP/reports/P50_TOP_source_audit.md)
- [TOP 数学](TOP/reports/P50_TOP_objective_audit.md)
- [TOP CPU](TOP/reports/P50_TOP_cpu_validation.md)
- [TOP Pilot](TOP/reports/P50_TOP_pilot.md)
- [MuToR 源码与 CPU](MuToR/reports/P50_MuToR_source_audit.md) · [架构](MuToR/reports/P50_MuToR_architecture.md) · [Pilot](MuToR/reports/P50_MuToR_pilot.md) · [固定与随机偏移](MuToR/reports/P50_MuToR_mechanism_ablations.md)
- [LightMTP 来源](LightMTP/reports/P50_LightMTP_source_audit.md) · [数学](LightMTP/reports/P50_LightMTP_mathematics.md) · [CPU](LightMTP/reports/P50_LightMTP_cpu_validation.md) · [Pilot](LightMTP/reports/P50_LightMTP_pilot.md) · [时间索引消融](LightMTP/reports/P50_LightMTP_mechanism_ablations.md)
- [最终判定及逐问回答](reports/P50_final_decision.md) · [排序](reports/P50_candidate_ranking.md) · [完整 CSV](reports/P50_experiment_summary.csv) · [资源](reports/P50_resource_summary.md) · [创新审计](reports/P50_novelty_audit.md)
- [逐请求身份检查](data/verification.json) · [SHA256 清单](SHA256SUMS)
