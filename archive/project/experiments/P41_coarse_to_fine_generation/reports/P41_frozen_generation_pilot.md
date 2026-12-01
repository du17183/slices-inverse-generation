# P41 冻结 MatterGPT Pilot 执行记录

**NOT RUN，CPU 放行条件失败。** 登记的样本清单是计划输入，用于区分真实 Oracle、部署预测和负对照。未执行任何新的 MatterGPT forward、抽样、CIF 重构或弛豫。P40 的档案 Tensor 在 CPU 重打分，所有 40 个组都保留，未替换实验臂。

| 臂 | 同一 seed42 预定处理 | 预定请求 | 实际请求 | 状态 |
|---|---|---:|---:|---|
| G0 | 冻结 MatterGPT + 原 C2 | 128 | 0 | CPU 门停止 |
| G1 | 同 M0，Oracle 真值桶 | 128 | 0 | CPU 门停止 |
| G2 | 同 M0，训练先验抽样计划 | 128 | 0 | CPU 门停止 |
| G3 | 同 M0，同晶系近目标置换的预测计划 | 128 | 0 | CPU 门停止 |
| G4 | Plan-aware C2 机制名。在仅 M0 可用时与 G2 同一实现 | G2 别名 | 0 | 没有独立样本 |

G1/G2/G3 的同机制控制共享 checkpoint SHA、Token 预算、采样参数、C2、请求输入、长度档与随机数。G1 的真实连续 N/D 已存档；本设计在比较时采用同精度的桶中心，避免用粒度差别抬高 Oracle。G0 对照沿用原模型接口。Pilot 会先检查 G1 相对 G0，再按合同决定 G2/G3。

所有实验臂的结构成功率、代理误差、多样性、单位分钟产出均未核查。此阶段没有 P41 生成结构文件、几何指纹或新采样轨迹。CPU 输入、历史前缀状态和重打分另有真实文件。设备只做只读预检，当前执行环境 NVIDIA 驱动不可访问；不影响由 CPU 结果触发的 STOP。 [判定](../data/decision.json) · [计划](../data/oracle_predicted_permuted_plan.csv) · [前缀状态](../data/closure_historical_prefixes.csv) · [设备预检](../logs/resource_preflight.txt)
