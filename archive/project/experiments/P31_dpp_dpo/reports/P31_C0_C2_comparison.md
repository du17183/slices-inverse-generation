# C0/C2 下的模型生成效应

本轮 DPO 未取得合格数据放行。P1、P2、P3 的 C0/C2 生成请求均为 0，唯一率、多样性、代理目标 MAE 和命中率均未定义。相对 P0 与 P2 的效果无法核查。P30 已冻结的 C0/C2 证据用于固定候选池选取及确定偏好标签的审计入口。

| 拟议臂 | C0 新请求 | C2 新请求 | 生成端点 |
| --- | ---: | ---: | --- |
| P0 冻结 M1 | 0 | 0 | 本轮未启动 |
| P1 普通 MLE | 0 | 0 | BLOCKED |
| P2 只用 Winner RFT | 0 | 0 | BLOCKED |
| P3 标准 DPO | 0 | 0 | BLOCKED |

【已直接核查】P31-A 所有 D0–D6 都选自同样的 C2 池。C0 只提供已有同条件模型的几何参照。选取质量及 DPP 的增益均为现有端点的集合效应，物性结果是现有冻结形成能代理。

[P31-A 数值](P31_dpp_selection_results.md) · [P30 已归档 C0/C2](../../P30_constrained_curriculum/reports/P30_C0_C2_generation_results.md)
