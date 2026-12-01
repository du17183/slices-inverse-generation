# P107 实验入口与冻结规则

[用户任务](../manifests/user_protocol.md) · [预设判据](../manifests/decision_protocol.md) · [判据 SHA](../manifests/prereg.sha256) · [执行身份](../manifests/execution.sha256)

固定 P104 Seed10401 MLE 第625步、183 vocab、窗口415、温度0.9、top-k 50、top-p 0.9、原 C2/P96。新名单按晶系在历史上实际的长度中位数分短/中/长，再在 −1.5、−1.0、−0.5 eV/atom 目标上填入同组。真实新长度和结构复杂度仅可在测完后描述，调度不能读取。新 ID 与 P104 归档检查无冲突，名单 60 开发、240 正式。私有 PCG64DXSM 根据固定 seed 与 Request ID 的哈希确定每个 token 索引的 U，四臂共用逆 CDF，不要求和历史共享 RNG 的同数字种子出现同 token。两套 RNG 的使用范围单列。

实际计时窗口、预热次数、顺序和 B3 参数先写入执行计划。正式主对照全部同一允许共享的 H20，按三个配对重复。区间只针对该固定检查点。主 GPU 指标为实际 CUDA stream 与同步墙钟，若无 kernel-only profile 则该字段明确缺失。端到端取冻结 P96、E3、共同库的完整耗时，结构与时间分别报。若使用串行组合口径，明确它无法替代并行流水线实测。单臂或仅出现耗时更快不能替代输出硬门。

[请求名单](../manifests/P107_request_manifest.csv) · [模型与词表](../manifests/P107_checkpoint_manifest.csv) · [执行计划](../manifests/execution_plan.json) · [源码身份](../manifests/P107_scheduler_manifest.csv)
